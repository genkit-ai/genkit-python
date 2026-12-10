# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Core tool action, run context, and response envelope helpers for the Genkit framework."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from types import UnionType
from typing import Any, Generic, Union, cast, get_args, get_origin, overload

from pydantic import BaseModel, TypeAdapter, ValidationError
from typing_extensions import TypeVar

from genkit._core._action import (
    NO_INPUT,
    Action,
    ActionContext,
    ActionKind,
    ActionResponse,
    CtxDefaultInputFn,
    DefaultedAction,
    DefaultInputCtxFn,
    DefaultInputFn,
    StreamResponse,
    get_func_description,
    json_schema_for,
    resolve_type_hints,
)
from genkit._core._error import ErrorReason, GenkitError
from genkit._core._model import (
    MultipartToolResponse,
    Part,
    as_part,
    dump_part as dump_part,
    dump_tool_metadata as dump_tool_metadata,
    dump_tool_output as dump_tool_output,
    live_payload_error as live_payload_error,
    wire_part_is_live as wire_part_is_live,
)
from genkit._core._telemetry._instrumentation import set_custom_metadata_attributes
from genkit._core._typing import MultipartToolResponse as MultipartToolResponseData, ToolDefinition

# Contravariant, like Action's InputT.
InputT = TypeVar('InputT', default=Any, contravariant=True)
OutputT = TypeVar('OutputT', default=Any)
ChunkT = TypeVar('ChunkT', default=Any)

# Solved per call by the ``Tool(...)`` overloads below.
_I = TypeVar('_I')
_O = TypeVar('_O')
_C = TypeVar('_C')

# Context variables for propagating resumed metadata to tools.
_tool_resumed_metadata: ContextVar[dict[str, Any] | None] = ContextVar('tool_resumed_metadata', default=None)
# Stashed copy of tool_request.input when restart replaces input (JSON; shape is per tool).
_tool_original_input: ContextVar[Any | None] = ContextVar('tool_original_input', default=None)  # noqa: ANN401
# Side-channel from Tool._invoke back to Tool._call_direct: Action._run records
# _invoke's return value directly as the span output and ActionResponse.response,
# so _invoke cannot return a (envelope, is_envelope) tuple. _call_direct installs
# a per-call list here; _invoke clears the var before running the handler (so
# nested tool calls stay isolated) and appends whether the handler returned a
# MultipartToolResponse.
_direct_call_returned_envelope: ContextVar[list[bool] | None] = ContextVar(
    'direct_call_returned_envelope',
    default=None,
)


def require_live_part(part: Part, *, tool_name: str | None = None, where: str = 'content') -> Part:
    """Return ``part`` as a :class:`Part` if it carries a live payload, else raise ``INVALID_ARGUMENT``."""
    p = as_part(part)
    dumped = dump_part(p, tool_name=tool_name, what=where)
    if wire_part_is_live(dumped):
        return p
    if tool_name is not None:
        raise live_payload_error(tool_name=tool_name, where=where)
    raise GenkitError(
        status='INVALID_ARGUMENT',
        message='MultipartToolResponse content includes a part with no live payload.',
        reason=ErrorReason.INVALID_PART,
    )


def as_multipart_tool_response(value: Any, *, tool_name: str | None = None) -> MultipartToolResponse[Any]:  # noqa: ANN401
    """Normalize a tool handler return into the envelope generate already speaks."""
    if isinstance(value, (MultipartToolResponse, MultipartToolResponseData)):
        content = value.content
        parts: list[Part] | None = None
        if content:
            parts = [require_live_part(as_part(part), tool_name=tool_name) for part in content]
        return MultipartToolResponse(
            output=dump_tool_output(value.output, tool_name=tool_name),
            content=parts,
            metadata=dump_tool_metadata(value.metadata, tool_name=tool_name),
        )
    return MultipartToolResponse(output=dump_tool_output(value, tool_name=tool_name))


NOT_ENVELOPE = object()


def envelope_output_type(ret: object) -> object:
    """Inner ``output`` type from a return annotation, or ``NOT_ENVELOPE``.

    People write ``-> MultipartToolResponse[ShotOut]`` so the model binds
    ``ShotOut``. This only peels that ``[T]``. Anything else (``-> str``,
    ``-> ShotOut``, no annotation) is ``NOT_ENVELOPE`` and define uses the
    inferred schema instead.
    """
    # ``type Shot = MultipartToolResponse[ShotOut]`` — unwrap and try again.
    if type(ret).__name__ == 'TypeAliasType':
        return envelope_output_type(getattr(ret, '__value__', None))
    # ``MultipartToolResponse[ShotOut]`` is a real Pydantic subclass at
    # runtime. ``get_origin`` is None; ``[ShotOut]`` lives here.
    meta = getattr(ret, '__pydantic_generic_metadata__', None)
    if isinstance(meta, dict):
        origin = meta.get('origin')
        if origin is MultipartToolResponse or origin is MultipartToolResponseData:
            args = meta.get('args') or ()
            return args[0] if args else Any
    origin = get_origin(ret)
    # Typing-only form, if the annotation never became a Pydantic subclass.
    if origin is MultipartToolResponse or origin is MultipartToolResponseData:
        args = get_args(ret)
        return args[0] if args else Any
    # Bare ``-> MultipartToolResponse``: output is anything.
    if ret is MultipartToolResponse or ret is MultipartToolResponseData:
        return Any
    # ``-> MultipartToolResponse[ShotOut] | None`` — one real type, peel it.
    if origin is Union or origin is UnionType:
        members = [a for a in get_args(ret) if a is not type(None)]
        if len(members) == 1:
            return envelope_output_type(members[0])
    return NOT_ENVELOPE


def _return_allows_none(ret: object) -> bool:
    """Return True when the outer return annotation permits returning ``None``."""
    if type(ret).__name__ == 'TypeAliasType':
        return _return_allows_none(getattr(ret, '__value__', None))
    if ret is type(None):
        return True
    origin = get_origin(ret)
    if origin is Union or origin is UnionType:
        return type(None) in get_args(ret)
    return False


class ToolContext(ActionContext[ChunkT]):
    """What a tool sees while it runs: request context, streaming, and resume state.

    Annotate a tool parameter with it to receive it:

        @ai.tool
        async def check_allergens(dish: str, ctx: ToolContext) -> str:
            return 'resumed' if ctx.is_resumed() else ctx.context.get('user', 'guest')

    ``ToolContext`` is not a ``FlowContext``. A helper shared by a tool and a
    flow takes the union:

        # 1. Read the caller's uid from either context
        def user_id(ctx: FlowContext | ToolContext) -> str:
            return ctx.context['auth']['uid']

        # 2. Call it from the tool
        @ai.tool
        async def list_allergies(guest: str, ctx: ToolContext) -> str:
            return f'{guest} ({user_id(ctx)}): shellfish'

        await list_allergies('Ana', context={'auth': {'uid': 'diner-42'}})
        # => 'Ana (diner-42): shellfish'

    On a restart after an interrupt, ``is_resumed()`` is ``True`` and
    ``resumed_metadata`` is the dict passed to
    ``interrupt.restart(resumed_metadata=...)``, or ``{}`` when the restart
    carried none. On a first run, ``resumed_metadata`` is ``None``. Check
    ``resumed_metadata is None`` so static type checkers narrow the dict:

        @ai.tool
        async def refund_order(order_id: str, ctx: ToolContext) -> str:
            # Interrupt is exported from genkit
            if ctx.resumed_metadata is None:
                raise Interrupt({'reason': 'needs approval'})
            approved = ctx.resumed_metadata.get('approved_by')
            return f'Refunded {order_id} (approved by {approved})'
    """

    def __init__(
        self,
        ctx: ActionContext[ChunkT],
        *,
        resumed_metadata: dict[str, Any] | None = None,
        original_input: Any = None,  # noqa: ANN401 - prior tool_request.input when replacing on restart
    ) -> None:
        """Initialize from the tool action's run context.

        Args:
            ctx: Parent action context
            resumed_metadata: Metadata from previous interrupt (if resumed)
            original_input: Original tool input before replacement (if resumed)
        """
        super().__init__(
            context=ctx.context,
            streaming_callback=ctx.streaming_callback,
        )
        self.resumed_metadata = resumed_metadata
        self.original_input = original_input

    def is_resumed(self) -> bool:
        """Return True if this run is a restart after an interrupt.

        Same as ``self.resumed_metadata is not None``. An empty ``{}`` still
        counts as resumed.
        """
        return self.resumed_metadata is not None


async def call_tool_fn(
    tool: Action[Any, Any, Any, Any],
    func: Callable[..., Awaitable[Any]],
    raw_input: object,
    ctx: ActionContext[Any],
) -> object:
    """Call a tool function with a ``ToolContext`` carrying resume state."""
    resumed_meta = _tool_resumed_metadata.get()
    # A bare restart() resumes with {}; it is still a resume.
    if resumed_meta is not None:
        # Record resumed metadata on the current span for observability.
        set_custom_metadata_attributes({'resumed': resumed_meta})
    # The ctx parameter always receives this ToolContext, whatever context
    # class it is annotated with; only ToolContext (or a union containing it)
    # types it correctly.
    tool_ctx = ToolContext(ctx, resumed_metadata=resumed_meta, original_input=_tool_original_input.get())
    return await tool.params.call(func, raw_input, tool_ctx)


class Tool(Action[InputT, Any, ChunkT, None], Generic[InputT, OutputT, ChunkT]):
    """A tool the model can call: a single :class:`~genkit._core._action.Action` of kind ``tool.v2``.

    Every tool registers under ``/tool.v2/<name>`` (``ActionKind.TOOL_V2``).

    - Calling ``await tool(x)`` directly returns what the handler returns:
      ``T`` for plain ``-> T`` handlers, and ``MultipartToolResponse[T]`` for
      multipart handlers.
    - Calling ``await tool.run(x)`` (used by ``generate()``, the Dev UI,
      reflection, and generic tool runners) always returns
      ``ActionResponse[MultipartToolResponse]`` carrying the wire envelope.
    - The action manifest's ``output_schema`` (and ``tool.definition().output_schema``)
      advertises the declared schema ``T``, not the envelope wrapper (``None``
      for bare ``-> MultipartToolResponse``).
    """

    _declared_output_type: TypeAdapter[Any] | None

    # One overload per handler shape, same as ``ai.tool`` / ``define_tool``, so
    # ``Tool(place_order)`` infers ``Tool[Order, Receipt, Step]`` from the function.
    @overload
    def __init__(
        self: Tool[Any, _O, _C],
        func: Callable[[ToolContext[_C], object], Awaitable[_O]],
        *,
        name: str | None = None,
        description: str | None = None,
        input_schema: type[BaseModel] | dict[str, object] | None = None,
    ) -> None: ...

    # The defaulted-input shapes are self-typed to DefaultedTool, so they
    # apply when define_tool builds one. Tool(fn) itself stays a Tool and
    # skips them. `(x = ..., ctx = None)` also fits (input, ctx); catch it first.
    @overload
    def __init__(
        self: DefaultedTool[_I, _O, _C],
        func: DefaultInputCtxFn[ToolContext[_C], _I, _O],
        *,
        name: str | None = None,
        description: str | None = None,
        input_schema: type[BaseModel] | dict[str, object] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: Tool[_I, _O, _C],
        func: Callable[[_I, ToolContext[_C]], Awaitable[_O]],
        *,
        name: str | None = None,
        description: str | None = None,
        input_schema: type[BaseModel] | dict[str, object] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: DefaultedTool[_I, _O, _C],
        func: CtxDefaultInputFn[ToolContext[_C], _I, _O],
        *,
        name: str | None = None,
        description: str | None = None,
        input_schema: type[BaseModel] | dict[str, object] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: Tool[_I, _O, _C],
        func: Callable[[ToolContext[_C], _I], Awaitable[_O]],
        *,
        name: str | None = None,
        description: str | None = None,
        input_schema: type[BaseModel] | dict[str, object] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: Tool[Any, _O, Any],
        func: Callable[[object], Awaitable[_O]],
        *,
        name: str | None = None,
        description: str | None = None,
        input_schema: type[BaseModel] | dict[str, object] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: Tool[None, _O, _C],
        func: Callable[[ToolContext[_C]], Awaitable[_O]],
        *,
        name: str | None = None,
        description: str | None = None,
        input_schema: type[BaseModel] | dict[str, object] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: DefaultedTool[_I, _O, Any],
        func: DefaultInputFn[_I, _O],
        *,
        name: str | None = None,
        description: str | None = None,
        input_schema: type[BaseModel] | dict[str, object] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: Tool[_I, _O, Any],
        func: Callable[[_I], Awaitable[_O]],
        *,
        name: str | None = None,
        description: str | None = None,
        input_schema: type[BaseModel] | dict[str, object] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: Tool[None, _O, Any],
        func: Callable[[], Awaitable[_O]],
        *,
        name: str | None = None,
        description: str | None = None,
        input_schema: type[BaseModel] | dict[str, object] | None = None,
    ) -> None: ...

    def __init__(
        self,
        func: Callable[..., Awaitable[Any]],
        *,
        name: str | None = None,
        description: str | None = None,
        input_schema: type[BaseModel] | dict[str, object] | None = None,
    ) -> None:
        """Build a tool from an async function without registering it.

        ``define_tool`` / ``@ai.tool`` register it. Passed straight to
        ``generate(tools=[...])``, it is an ephemeral tool for that call.

        Args:
            func: Async tool implementation. It takes at most one input,
                annotated with a type that has a JSON schema, plus an optional
                ``ToolContext`` parameter.
            name: Tool name for the model. Defaults to ``func.__name__``.
            description: Sent to the model. Defaults to the function docstring.
            input_schema: Optional input schema override (Pydantic model or JSON-schema dict).

        Raises:
            TypeError: If ``func`` is not a coroutine function, takes more than one input,
                or its input has no annotation or no JSON schema.
            ValueError: If no ``name`` is given and ``func`` has no ``__name__``.

        Example:
            from genkit import Tool

            async def lookup_price(sku: str) -> str:
                return '12.00'

            ephemeral = Tool(lookup_price, name='lookup_price')
            res = await ai.generate(prompt='Price of SKU-1?', tools=[ephemeral])
        """
        # A callable instance with `async def __call__` is async too.
        if not (inspect.iscoroutinefunction(func) or inspect.iscoroutinefunction(type(func).__call__)):
            raise TypeError(f'Tool function must be async. Got sync function: {getattr(func, "__name__", repr(func))}')
        tool_name = name if name is not None else getattr(func, '__name__', None)
        if tool_name is None:
            raise ValueError(f'Cannot infer a tool name from {func!r}; pass name= explicitly.')
        tool_description = get_func_description(func, description)

        async def tool_fn(raw_input: object, ctx: ActionContext[Any]) -> Any:  # noqa: ANN401
            return await call_tool_fn(self, func, raw_input, ctx)

        super().__init__(
            kind=ActionKind.TOOL_V2,
            name=tool_name,
            fn=tool_fn,
            metadata_fn=func,
            description=tool_description,
            input_schema=input_schema,
        )

        ret_hint = resolve_type_hints(func).get('return')
        inner = envelope_output_type(ret_hint)
        self._returns_envelope: bool = inner is not NOT_ENVELOPE
        self._allows_none_return: bool = _return_allows_none(ret_hint)
        if inner is NOT_ENVELOPE:
            self._declared_output_type = self._output_type
        elif inner is Any or inner is object or isinstance(inner, str):
            self._declared_output_type = None
            self._output_type = None
            self._set_output_schema(None)
        else:
            output_adapter, output_schema = json_schema_for(
                inner,
                kind=self._kind,
                name=self._name,
                label='output',
            )
            self._declared_output_type = output_adapter
            self._output_type = output_adapter
            self._set_output_schema(output_schema)

    @overload
    @classmethod
    def from_action(cls, action: Tool[InputT, OutputT, ChunkT]) -> Tool[InputT, OutputT, ChunkT]: ...

    @overload
    @classmethod
    def from_action(cls, action: Action[InputT, Any, ChunkT, Any]) -> Tool[InputT, Any, ChunkT]: ...

    @classmethod
    def from_action(cls, action: Action[InputT, Any, ChunkT, Any]) -> Tool[InputT, Any, ChunkT]:
        """View a tool ``Action`` that wasn't built as a ``Tool`` (plugin, DAP, hand-registered) as one.

        Shares the action's function and metadata.
        """
        if isinstance(action, Tool):
            return cast(Tool[InputT, Any, ChunkT], action)  # pyrefly: ignore[redundant-cast] - ty needs it
        return _ActionTool(action)

    def definition(self) -> ToolDefinition:
        """Return the wire-format ToolDefinition for this tool.

        ``output_schema`` is what the model binds: ``T`` for ``-> T`` and for
        ``-> MultipartToolResponse[T]``, ``None`` for a bare
        ``-> MultipartToolResponse``.
        """
        return ToolDefinition(
            name=self.name,
            description=self.description or '',
            input_schema=self.input_schema,
            output_schema=self.output_schema,
        )

    async def _call_direct(
        self,
        input: Any = NO_INPUT,  # noqa: ANN401 - NO_INPUT or InputT
        *,
        context: dict[str, Any] | None = None,
    ) -> OutputT:
        """Run the tool action and return what the handler returned (envelope or plain value)."""
        # _invoke populates this list with whether the handler returned an envelope.
        returned_envelope: list[bool] = []
        token = _direct_call_returned_envelope.set(returned_envelope)
        try:
            envelope = cast(MultipartToolResponse[Any], (await self._run(input, context=context)).response)
        finally:
            _direct_call_returned_envelope.reset(token)
        if returned_envelope and returned_envelope[-1]:
            return cast(OutputT, envelope)
        # Keep bare returns wrapped when the handler is annotated -> MultipartToolResponse[T]
        # (unless -> MultipartToolResponse[T] | None returned None).
        if self._returns_envelope and not (self._allows_none_return and envelope.output is None):
            return cast(OutputT, envelope)
        return cast(OutputT, envelope.output)

    @overload
    async def __call__(
        self: Tool[None, OutputT, ChunkT],
        input: None = None,
        *,
        context: dict[str, Any] | None = None,
    ) -> OutputT: ...

    @overload
    async def __call__(
        self,
        input: InputT,
        *,
        context: dict[str, Any] | None = None,
    ) -> OutputT: ...

    async def __call__(
        self: Tool[Any, OutputT, ChunkT],
        input: InputT | None = NO_INPUT,
        *,
        context: dict[str, Any] | None = None,
    ) -> OutputT:
        """Call the tool directly, returning what the handler returns.

        Plain ``-> T`` handlers return ``T``; multipart handlers return
        ``MultipartToolResponse[T]``. Use ``tool.run(...)`` to always receive
        the wire ``ActionResponse[MultipartToolResponse]`` envelope.
        """
        return await self._call_direct(input, context=context)

    @overload
    async def run(
        self: Tool[None, MultipartToolResponse[_O], ChunkT],
        input: None = None,
        *,
        on_chunk: Callable[[ChunkT], None] | None = None,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> ActionResponse[MultipartToolResponse[_O]]: ...

    @overload
    async def run(
        self: Tool[None, MultipartToolResponse[_O] | None, ChunkT],
        input: None = None,
        *,
        on_chunk: Callable[[ChunkT], None] | None = None,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> ActionResponse[MultipartToolResponse[_O]]: ...

    @overload
    async def run(
        self: Tool[None, OutputT, ChunkT],
        input: None = None,
        *,
        on_chunk: Callable[[ChunkT], None] | None = None,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> ActionResponse[MultipartToolResponse[OutputT]]: ...

    @overload
    async def run(
        self: Tool[InputT, MultipartToolResponse[_O], ChunkT],
        input: InputT,
        *,
        on_chunk: Callable[[ChunkT], None] | None = None,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> ActionResponse[MultipartToolResponse[_O]]: ...

    @overload
    async def run(
        self: Tool[InputT, MultipartToolResponse[_O] | None, ChunkT],
        input: InputT,
        *,
        on_chunk: Callable[[ChunkT], None] | None = None,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> ActionResponse[MultipartToolResponse[_O]]: ...

    @overload
    async def run(
        self: Tool[InputT, OutputT, ChunkT],
        input: InputT,
        *,
        on_chunk: Callable[[ChunkT], None] | None = None,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> ActionResponse[MultipartToolResponse[OutputT]]: ...

    async def run(
        self: Tool[Any, Any, ChunkT],
        input: InputT | None = NO_INPUT,
        *,
        on_chunk: Callable[[ChunkT], None] | None = None,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> ActionResponse[MultipartToolResponse[Any]]:
        """Run the tool and return the wire ``ActionResponse[MultipartToolResponse]`` envelope.

        Used by ``generate()``, the Dev UI, reflection, and generic tool runners.
        Call ``await tool(...)`` directly to receive the handler's return value.
        """
        return await self._run(
            input,
            on_chunk=on_chunk,
            context=context,
            telemetry_labels=telemetry_labels,
            init=init,
        )

    @overload
    def stream(
        self: Tool[None, MultipartToolResponse[_O], ChunkT],
        input: None = None,
        *,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> StreamResponse[ChunkT, MultipartToolResponse[_O]]: ...

    @overload
    def stream(
        self: Tool[None, MultipartToolResponse[_O] | None, ChunkT],
        input: None = None,
        *,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> StreamResponse[ChunkT, MultipartToolResponse[_O]]: ...

    @overload
    def stream(
        self: Tool[None, OutputT, ChunkT],
        input: None = None,
        *,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> StreamResponse[ChunkT, MultipartToolResponse[OutputT]]: ...

    @overload
    def stream(
        self: Tool[InputT, MultipartToolResponse[_O], ChunkT],
        input: InputT,
        *,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> StreamResponse[ChunkT, MultipartToolResponse[_O]]: ...

    @overload
    def stream(
        self: Tool[InputT, MultipartToolResponse[_O] | None, ChunkT],
        input: InputT,
        *,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> StreamResponse[ChunkT, MultipartToolResponse[_O]]: ...

    @overload
    def stream(
        self: Tool[InputT, OutputT, ChunkT],
        input: InputT,
        *,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> StreamResponse[ChunkT, MultipartToolResponse[OutputT]]: ...

    def stream(
        self: Tool[Any, Any, ChunkT],
        input: InputT | None = NO_INPUT,
        *,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> StreamResponse[ChunkT, MultipartToolResponse[Any]]:
        """Stream chunks from the tool and resolve its wire ``MultipartToolResponse`` envelope."""
        return self._stream(
            input,
            context=context,
            telemetry_labels=telemetry_labels,
            init=init,
        )

    def _wrap_response(self, value: object) -> tuple[MultipartToolResponse[Any], bool]:
        """Normalize a handler return into a validated ``MultipartToolResponse``.

        Validates the envelope (live parts, JSON-serializable metadata and
        output) and parses ``output`` against the declared return type ``T``.
        An explicit ``MultipartToolResponse`` may omit ``output`` (``None``); a
        plain return is always validated against ``T``.
        """
        if isinstance(value, (MultipartToolResponse, MultipartToolResponseData)):
            is_envelope = True
            raw_output: object = value.output
            raw_content = value.content
            raw_metadata = value.metadata
        else:
            is_envelope = False
            raw_output = value
            raw_content = None
            raw_metadata = None

        parts: list[Part] | None = None
        if raw_content:
            parts = [require_live_part(as_part(part), tool_name=self.name) for part in raw_content]

        if raw_metadata is not None:
            dump_tool_metadata(raw_metadata, tool_name=self.name)

        output: object = raw_output
        if self._declared_output_type is not None and (
            output is not None or not (is_envelope or self._allows_none_return)
        ):
            try:
                output = self._declared_output_type.validate_python(output)
            except ValidationError as e:
                raise GenkitError(
                    message=f"Tool '{self.name}' returned an output that doesn't match its return annotation",
                    status='INTERNAL',
                    cause=e,
                    reason=ErrorReason.INVALID_OUTPUT,
                ) from e

        # Check JSON-serializability on every call path, not just inside generate.
        dump_tool_output(output, tool_name=self.name)

        return (
            MultipartToolResponse(
                output=output,
                content=parts,
                metadata=raw_metadata,
            ),
            is_envelope,
        )

    async def _invoke(self, input: object | None, ctx: ActionContext) -> MultipartToolResponse[Any]:
        """Run the function, wrap into ``MultipartToolResponse``, and validate envelope and output."""
        # Capture _call_direct's slot and clear the ContextVar before running the
        # handler so nested tool calls (tool_a -> tool_b) cannot write to our slot.
        caller_slot = _direct_call_returned_envelope.get()
        token = _direct_call_returned_envelope.set(None) if caller_slot is not None else None
        try:
            raw = await super()._invoke(input, ctx)
        finally:
            if token is not None:
                _direct_call_returned_envelope.reset(token)
        envelope, is_envelope = self._wrap_response(raw)
        if caller_slot is not None:
            caller_slot.append(is_envelope)
        return envelope


class DefaultedTool(
    DefaultedAction[InputT, Any, ChunkT, None],
    Tool[InputT, OutputT, ChunkT],
    Generic[InputT, OutputT, ChunkT],
):
    """A ``Tool`` whose function gives the input a default.

    ``@ai.tool`` and ``define_tool`` return one for ``async def
    check_allergens(dish: str = 'pad thai')``. ``await check_allergens()``
    runs with the default; ``await check_allergens(None)`` is a type error.
    It's still a ``Tool``, so a ``Tool[str, str]`` annotation accepts it.
    """

    @overload
    async def __call__(
        self,
        *,
        context: dict[str, Any] | None = None,
    ) -> OutputT: ...

    @overload
    async def __call__(
        self,
        input: InputT,
        *,
        context: dict[str, Any] | None = None,
    ) -> OutputT: ...

    async def __call__(
        self,
        input: Any = NO_INPUT,  # noqa: ANN401 - NO_INPUT or InputT
        *,
        context: dict[str, Any] | None = None,
    ) -> OutputT:
        """Call the tool directly, returning what the handler returns."""
        return await self._call_direct(input, context=context)

    @overload
    async def run(  # pyrefly: ignore[bad-override]
        self: DefaultedTool[InputT, MultipartToolResponse[_O], ChunkT],
        *,
        on_chunk: Callable[[ChunkT], None] | None = None,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> ActionResponse[MultipartToolResponse[_O]]: ...

    @overload
    async def run(
        self: DefaultedTool[InputT, MultipartToolResponse[_O] | None, ChunkT],
        *,
        on_chunk: Callable[[ChunkT], None] | None = None,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> ActionResponse[MultipartToolResponse[_O]]: ...

    @overload
    async def run(
        self: DefaultedTool[InputT, OutputT, ChunkT],
        *,
        on_chunk: Callable[[ChunkT], None] | None = None,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> ActionResponse[MultipartToolResponse[OutputT]]: ...

    @overload
    async def run(
        self: DefaultedTool[InputT, MultipartToolResponse[_O], ChunkT],
        input: InputT,
        *,
        on_chunk: Callable[[ChunkT], None] | None = None,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> ActionResponse[MultipartToolResponse[_O]]: ...

    @overload
    async def run(
        self: DefaultedTool[InputT, MultipartToolResponse[_O] | None, ChunkT],
        input: InputT,
        *,
        on_chunk: Callable[[ChunkT], None] | None = None,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> ActionResponse[MultipartToolResponse[_O]]: ...

    @overload
    async def run(
        self: DefaultedTool[InputT, OutputT, ChunkT],
        input: InputT,
        *,
        on_chunk: Callable[[ChunkT], None] | None = None,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> ActionResponse[MultipartToolResponse[OutputT]]: ...

    async def run(
        self: DefaultedTool[Any, Any, ChunkT],
        input: Any = NO_INPUT,  # noqa: ANN401 - NO_INPUT or InputT
        *,
        on_chunk: Callable[[ChunkT], None] | None = None,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> ActionResponse[MultipartToolResponse[Any]]:
        """Run the tool and return the wire ``ActionResponse[MultipartToolResponse]`` envelope."""
        return await self._run(
            input,
            on_chunk=on_chunk,
            context=context,
            telemetry_labels=telemetry_labels,
            init=init,
        )

    @overload
    def stream(  # pyrefly: ignore[bad-override]
        self: DefaultedTool[InputT, MultipartToolResponse[_O], ChunkT],
        *,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> StreamResponse[ChunkT, MultipartToolResponse[_O]]: ...

    @overload
    def stream(
        self: DefaultedTool[InputT, MultipartToolResponse[_O] | None, ChunkT],
        *,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> StreamResponse[ChunkT, MultipartToolResponse[_O]]: ...

    @overload
    def stream(
        self: DefaultedTool[InputT, OutputT, ChunkT],
        *,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> StreamResponse[ChunkT, MultipartToolResponse[OutputT]]: ...

    @overload
    def stream(
        self: DefaultedTool[InputT, MultipartToolResponse[_O], ChunkT],
        input: InputT,
        *,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> StreamResponse[ChunkT, MultipartToolResponse[_O]]: ...

    @overload
    def stream(
        self: DefaultedTool[InputT, MultipartToolResponse[_O] | None, ChunkT],
        input: InputT,
        *,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> StreamResponse[ChunkT, MultipartToolResponse[_O]]: ...

    @overload
    def stream(
        self: DefaultedTool[InputT, OutputT, ChunkT],
        input: InputT,
        *,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> StreamResponse[ChunkT, MultipartToolResponse[OutputT]]: ...

    def stream(
        self: DefaultedTool[Any, Any, ChunkT],
        input: Any = NO_INPUT,  # noqa: ANN401 - NO_INPUT or InputT
        *,
        context: dict[str, Any] | None = None,
        telemetry_labels: dict[str, object] | None = None,
        init: None = None,
    ) -> StreamResponse[ChunkT, MultipartToolResponse[Any]]:
        """Stream chunks from the tool and resolve its wire ``MultipartToolResponse`` envelope."""
        return self._stream(
            input,
            context=context,
            telemetry_labels=telemetry_labels,
            init=init,
        )


class _ActionTool(Tool[InputT, OutputT, ChunkT]):
    """A ``Tool`` view over a plain ``Action`` registered outside ``Tool``."""

    def __init__(self, action: Action[InputT, Any, ChunkT, Any]) -> None:
        Action.__init__(
            self,
            kind=action.kind,
            name=action.name,
            fn=action._fn,
            metadata_fn=action._user_fn if action._fn_is_wrapper else None,
            description=action.description,
            metadata=action.metadata,
            span_metadata=action._span_metadata,
            config_schema=action.config_schema,
            _strict_io=action._strict_io,
            _io_schemas=(action.input_schema, action.output_schema or {}),
        )
        self._input_type = action._input_type
        self._input_class = action._input_class
        self.input_schema = action.input_schema
        self._output_type = action._output_type
        self._set_output_schema(action.output_schema)
        ret_hint = resolve_type_hints(action._user_fn).get('return')
        inner = envelope_output_type(ret_hint)
        # Recorded for downstream exporters (e.g. MCP server) that may only
        # advertise structured output schemas for non-envelope tools.
        self._returns_envelope = inner is not NOT_ENVELOPE
        self._allows_none_return = _return_allows_none(ret_hint)
        if inner is NOT_ENVELOPE:
            self._declared_output_type = action._output_type
        elif inner is Any or inner is object or isinstance(inner, str):
            self._declared_output_type = None
            self._output_type = None
            if action.output_schema is None or action.output_schema.get('title') == 'MultipartToolResponse':
                self._set_output_schema(None)
        else:
            output_adapter, output_schema = json_schema_for(
                inner,
                kind=self._kind,
                name=self._name,
                label='output',
            )
            self._declared_output_type = output_adapter
            self._output_type = output_adapter
            self._set_output_schema(output_schema)
        self._init_type = action._init_type
        if hasattr(action, '_init_schema'):
            self._init_schema = action._init_schema
