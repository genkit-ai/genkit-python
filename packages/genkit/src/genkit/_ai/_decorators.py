# Copyright 2025 Google LLC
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

"""Flow and tool decorator classes for type-safe registration."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, TypeVar, overload

from pydantic import BaseModel

from genkit._ai._tools import define_tool
from genkit._core._action import (
    CtxDefaultInputCoroFn,
    CtxDefaultInputFn,
    DefaultInputCoroFn,
    DefaultInputCtxCoroFn,
    DefaultInputCtxFn,
    DefaultInputFn,
    FlowContext,
)
from genkit._core._flow import DefaultedFlow, Flow, define_flow
from genkit._core._model import MultipartToolResponse
from genkit._core._registry import Registry
from genkit._core._tool import DefaultedTool, Tool, ToolContext

# TypeVars for generic input/output typing
InputT = TypeVar('InputT')
OutputT = TypeVar('OutputT')
ChunkT = TypeVar('ChunkT')


class _FlowDecorator:
    """Decorator class for flow registration with proper type inference."""

    def __init__(self, registry: Registry, name: str | None, description: str | None) -> None:
        self._registry = registry
        self._name = name
        self._description = description

    # Overload order matters: checkers pick the first matching overload.
    #
    # - A defaulted input (`async def f(x: str = '...')`) matches the
    #   Default*Fn Protocols and returns DefaultedFlow[str, ...]: the input may
    #   be omitted, but None isn't a str. `(x = ..., ctx = None)` also fits
    #   the (input, ctx) shape, so DefaultInputCtxFn comes before it.
    # - `(x: Any)` and `(x: object)` also accept a FlowContext, so they'd match
    #   the ctx-only shape and type as Flow[None, ...]. The `object` shapes
    #   come first and catch them as Flow[Any, ...]. A real `(ctx: FlowContext)`
    #   can't take an `object`, so it skips them.
    # - ty follows the typing spec's overload rule for Any: `(x: Any)` matches
    #   overloads with different returns, so ty types it Unknown. That's the
    #   best any arrangement can do there without breaking `(ctx: FlowContext)`.
    @overload
    def __call__(
        self, func: Callable[[FlowContext[ChunkT], object], Awaitable[OutputT]]
    ) -> Flow[Any, OutputT, ChunkT]: ...

    @overload
    def __call__(
        self, func: DefaultInputCtxFn[FlowContext[ChunkT], InputT, OutputT]
    ) -> DefaultedFlow[InputT, OutputT, ChunkT]: ...

    @overload
    def __call__(
        self, func: Callable[[InputT, FlowContext[ChunkT]], Awaitable[OutputT]]
    ) -> Flow[InputT, OutputT, ChunkT]: ...

    @overload
    def __call__(
        self, func: CtxDefaultInputFn[FlowContext[ChunkT], InputT, OutputT]
    ) -> DefaultedFlow[InputT, OutputT, ChunkT]: ...

    @overload
    def __call__(
        self, func: Callable[[FlowContext[ChunkT], InputT], Awaitable[OutputT]]
    ) -> Flow[InputT, OutputT, ChunkT]: ...

    @overload
    def __call__(self, func: Callable[[object], Awaitable[OutputT]]) -> Flow[Any, OutputT]: ...

    @overload
    def __call__(self, func: Callable[[FlowContext[ChunkT]], Awaitable[OutputT]]) -> Flow[None, OutputT, ChunkT]: ...

    @overload
    def __call__(self, func: DefaultInputFn[InputT, OutputT]) -> DefaultedFlow[InputT, OutputT]: ...

    @overload
    def __call__(self, func: Callable[[InputT], Awaitable[OutputT]]) -> Flow[InputT, OutputT]: ...

    @overload
    def __call__(self, func: Callable[[], Awaitable[OutputT]]) -> Flow[None, OutputT]: ...

    def __call__(self, func: Callable[..., Awaitable[Any]]) -> Flow[Any, Any, Any]:
        return define_flow(self._registry, func, self._name, self._description)


class _ToolDecorator:
    """Decorator for tool registration where ``await tool(...)`` returns ``MultipartToolResponse[OutputT]``."""

    def __init__(
        self,
        registry: Registry,
        name: str | None,
        description: str | None,
        input_schema: type[BaseModel] | dict[str, object] | None,
    ) -> None:
        self._registry = registry
        self._name = name
        self._description = description
        self._input_schema = input_schema

    # Same order as define_tool's overloads: context-only before input-only,
    # since a ``ctx`` function also fits ``[InputT]``, and
    # ``MultipartToolResponse[OutputT]`` before plain ``OutputT`` so a
    # multipart handler does not double-wrap.
    @overload
    def __call__(
        self, func: Callable[[ToolContext[ChunkT], object], Coroutine[Any, Any, MultipartToolResponse[OutputT]]]
    ) -> Tool[Any, OutputT, ChunkT]: ...

    @overload
    def __call__(
        self, func: Callable[[ToolContext[ChunkT], object], Awaitable[OutputT]]
    ) -> Tool[Any, OutputT, ChunkT]: ...

    @overload
    def __call__(
        self, func: DefaultInputCtxCoroFn[ToolContext[ChunkT], InputT, MultipartToolResponse[OutputT]]
    ) -> DefaultedTool[InputT, OutputT, ChunkT]: ...

    @overload
    def __call__(
        self, func: DefaultInputCtxFn[ToolContext[ChunkT], InputT, OutputT]
    ) -> DefaultedTool[InputT, OutputT, ChunkT]: ...

    @overload
    def __call__(
        self, func: Callable[[InputT, ToolContext[ChunkT]], Coroutine[Any, Any, MultipartToolResponse[OutputT]]]
    ) -> Tool[InputT, OutputT, ChunkT]: ...

    @overload
    def __call__(
        self, func: Callable[[InputT, ToolContext[ChunkT]], Awaitable[OutputT]]
    ) -> Tool[InputT, OutputT, ChunkT]: ...

    @overload
    def __call__(
        self, func: CtxDefaultInputCoroFn[ToolContext[ChunkT], InputT, MultipartToolResponse[OutputT]]
    ) -> DefaultedTool[InputT, OutputT, ChunkT]: ...

    @overload
    def __call__(
        self, func: CtxDefaultInputFn[ToolContext[ChunkT], InputT, OutputT]
    ) -> DefaultedTool[InputT, OutputT, ChunkT]: ...

    @overload
    def __call__(
        self, func: Callable[[ToolContext[ChunkT], InputT], Coroutine[Any, Any, MultipartToolResponse[OutputT]]]
    ) -> Tool[InputT, OutputT, ChunkT]: ...

    @overload
    def __call__(
        self, func: Callable[[ToolContext[ChunkT], InputT], Awaitable[OutputT]]
    ) -> Tool[InputT, OutputT, ChunkT]: ...

    @overload
    def __call__(
        self, func: Callable[[object], Coroutine[Any, Any, MultipartToolResponse[OutputT]]]
    ) -> Tool[Any, OutputT]: ...

    @overload
    def __call__(self, func: Callable[[object], Awaitable[OutputT]]) -> Tool[Any, OutputT]: ...

    @overload
    def __call__(
        self, func: Callable[[ToolContext[ChunkT]], Coroutine[Any, Any, MultipartToolResponse[OutputT]]]
    ) -> Tool[None, OutputT, ChunkT]: ...

    @overload
    def __call__(self, func: Callable[[ToolContext[ChunkT]], Awaitable[OutputT]]) -> Tool[None, OutputT, ChunkT]: ...

    @overload
    def __call__(
        self, func: DefaultInputCoroFn[InputT, MultipartToolResponse[OutputT]]
    ) -> DefaultedTool[InputT, OutputT]: ...

    @overload
    def __call__(self, func: DefaultInputFn[InputT, OutputT]) -> DefaultedTool[InputT, OutputT]: ...

    @overload
    def __call__(
        self, func: Callable[[InputT], Coroutine[Any, Any, MultipartToolResponse[OutputT]]]
    ) -> Tool[InputT, OutputT]: ...

    @overload
    def __call__(self, func: Callable[[InputT], Awaitable[OutputT]]) -> Tool[InputT, OutputT]: ...

    @overload
    def __call__(
        self, func: Callable[[], Coroutine[Any, Any, MultipartToolResponse[OutputT]]]
    ) -> Tool[None, OutputT]: ...

    @overload
    def __call__(self, func: Callable[[], Awaitable[OutputT]]) -> Tool[None, OutputT]: ...

    def __call__(self, func: Callable[..., Awaitable[Any]]) -> Tool[Any, Any, Any]:
        return define_tool(
            self._registry,
            func,
            self._name,
            self._description,
            input_schema=self._input_schema,
        )
