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

"""Anthropic model implementations.

Supports Prompt Caching, PDF/Document input, and extended thinking in
addition to standard chat, vision, and tool-calling capabilities.

See:
    - Cache control: https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching
    - Document input: https://docs.anthropic.com/en/docs/build-with-claude/pdf-support
"""

import json
from collections.abc import Sequence
from typing import Any, Literal, Protocol, TypeAlias, cast

import httpx
from anthropic import (
    APIConnectionError,
    APIError,
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
    AsyncAnthropic,
    AsyncAnthropicVertex,
)
from anthropic.types import Message as AnthropicMessage

from genkit import FinishReason, GenkitError, Message, ModelResponse, ModelResponseChunk, Part, Role, get_logger
from genkit.model import ConstrainedSupport, GenerationUsage, ModelContext, ModelRequest, ToolRequest
from genkit.plugin_api import StatusName, provider_error
from genkit_anthropic._config import AnthropicConfig
from genkit_anthropic._model_info import get_model_info
from genkit_anthropic._utils import (
    build_cache_usage,
    get_cache_control,
    get_redacted_thinking_data,
    get_thinking_signature,
    maybe_strip_fences,
    to_anthropic_media,
)

logger = get_logger(__name__)

DEFAULT_MAX_OUTPUT_TOKENS = 4096
# Vertex rejects task_budget without this header, so the field brings it on every backend.
TASK_BUDGET_BETA = 'task-budgets-2026-03-13'

# Every SDK client AnthropicModel sends through; they share messages and beta.messages.
ClaudeClient: TypeAlias = AsyncAnthropic | AsyncAnthropicVertex


class _ModelDumpable(Protocol):
    """Minimal protocol for Pydantic-like config objects."""

    def model_dump(self, *, exclude_none: bool = False, by_alias: bool = False) -> dict[str, object]:
        """Dump model fields."""
        ...


# Error types Anthropic reports in an error body. A stream that already
# returned 200 reports a later failure only this way, as an SSE `error` event.
# See https://docs.anthropic.com/en/api/errors
_ERROR_TYPE_TO_STATUS: dict[str, StatusName] = {
    'invalid_request_error': 'INVALID_ARGUMENT',
    'request_too_large': 'INVALID_ARGUMENT',
    'authentication_error': 'UNAUTHENTICATED',
    'permission_error': 'PERMISSION_DENIED',
    'not_found_error': 'NOT_FOUND',
    'rate_limit_error': 'RESOURCE_EXHAUSTED',
    # HTTP 402, which has no canonical status. Same as OpenAI's
    # insufficient_quota: Fallback can switch providers.
    'billing_error': 'RESOURCE_EXHAUSTED',
    'timeout_error': 'DEADLINE_EXCEEDED',
    'api_error': 'INTERNAL',
    'overloaded_error': 'UNAVAILABLE',
}


def _error_body_detail(body: object) -> tuple[str | None, str | None]:
    """Read ``(type, message)`` from ``{'type': 'error', 'error': {'type': ..., 'message': ...}}``."""
    if not isinstance(body, dict):
        return None, None
    detail = cast(dict[str, object], body).get('error')
    if not isinstance(detail, dict):
        return None, None
    detail = cast(dict[str, object], detail)
    error_type = detail.get('type')
    message = detail.get('message')
    return (
        error_type if isinstance(error_type, str) else None,
        message if isinstance(message, str) and message else None,
    )


def _from_anthropic_error(error: APIError) -> GenkitError:
    """Convert an Anthropic SDK error to its Genkit equivalent.

    A known error type in the body decides the status, then the HTTP code;
    an unmapped code with no known type is UNKNOWN. A timeout is
    DEADLINE_EXCEEDED and a dropped or refused connection is UNAVAILABLE,
    so retry can try again. An unreadable 2xx response is INTERNAL.
    """
    if isinstance(error, APITimeoutError):
        return provider_error(error, status='DEADLINE_EXCEEDED', message=error.message)
    if isinstance(error, APIConnectionError):
        return provider_error(error, status='UNAVAILABLE', message=error.message)
    if isinstance(error, APIResponseValidationError):
        return provider_error(error, status='INTERNAL', message=error.message)
    if not isinstance(error, APIStatusError):
        return provider_error(error, message=error.message)

    error_type, body_message = _error_body_detail(error.body)
    status: StatusName | None = _ERROR_TYPE_TO_STATUS.get(error_type) if error_type else None
    # 529 is Anthropic's overloaded status.
    if status is None and error.status_code == 529:
        status = 'UNAVAILABLE'
    message = error.message
    # A stream that already returned 200 reports its failure as an SSE error
    # event, and the SDK sets that error's message to the repr of the body.
    if error.status_code < 400:
        message = body_message or message
    return provider_error(
        error,
        http_status=error.status_code,
        status=status,
        headers=error.response.headers,
        message=message,
    )


def _to_anthropic_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Transform a JSON schema for Anthropic structured output.

    Anthropic requires ``additionalProperties: false`` on all object
    types.  This recursively adds it.

    See:
        https://docs.anthropic.com/en/docs/build-with-claude/structured-outputs#json-schema-limitations
    """
    out = dict(schema)
    out.pop('$schema', None)
    if out.get('type') == 'object':
        out['additionalProperties'] = False
    for key, value in out.items():
        if isinstance(value, dict):
            out[key] = _to_anthropic_schema(value)
    return out


# The field a non-object tool input rides under on the wire.
_TOOL_INPUT_FIELD = 'input'


def _wraps_tool_input(schema: dict[str, Any] | None) -> bool:
    """Whether a tool's input has to ride under ``input`` to reach Claude.

    Claude only takes object tool inputs, so ``city: str`` or ``cities: list[str]``
    would be a 400. A schema with properties but no type is still an object.
    """
    if not schema:
        return False
    if 'type' in schema:
        return schema['type'] != 'object'
    return 'properties' not in schema


def _is_nullable(schema: dict[str, Any]) -> bool:
    schema_type = schema.get('type')
    if schema_type == 'null' or (isinstance(schema_type, list) and 'null' in schema_type):
        return True
    variants = schema.get('anyOf') or schema.get('oneOf') or []
    return any(isinstance(v, dict) and _is_nullable(cast(dict[str, Any], v)) for v in variants)


def _to_tool_input_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Ensure a tool input schema is valid for the Anthropic API.

    Anthropic rejects a missing, empty, or non-object ``input_schema`` with a
    400. No-input tools get an empty object schema; anything else that isn't an
    object goes under ``input``, left optional when it accepts None so Claude
    can leave it out.
    """
    if not schema:
        return {'type': 'object', 'properties': {}}
    if _wraps_tool_input(schema):
        wrapped: dict[str, Any] = {'type': 'object', 'properties': {_TOOL_INPUT_FIELD: schema}}
        if not _is_nullable(schema):
            wrapped['required'] = [_TOOL_INPUT_FIELD]
        return wrapped
    if 'type' not in schema:
        return {**schema, 'type': 'object'}
    return schema


def _wrapped_tool_names(request: ModelRequest) -> frozenset[str]:
    return frozenset(t.name for t in request.tools or [] if _wraps_tool_input(t.input_schema))


def _from_tool_input(name: str, tool_input: object, wrapped_tools: frozenset[str]) -> object:
    """The value the tool runs with: Claude's ``{'input': x}`` becomes ``x`` for a wrapped tool."""
    if name in wrapped_tools and isinstance(tool_input, dict):
        return cast(dict[str, object], tool_input).get(_TOOL_INPUT_FIELD)
    return tool_input


def _normalize_config(config: object | None) -> AnthropicConfig:
    """Normalize supported config inputs to ``AnthropicConfig``."""
    if config is None:
        return AnthropicConfig()
    if isinstance(config, AnthropicConfig):
        return config
    if isinstance(config, dict):
        return AnthropicConfig.model_validate(config)
    if hasattr(config, 'model_dump'):
        return AnthropicConfig.model_validate(
            cast(_ModelDumpable, config).model_dump(exclude_none=True, by_alias=False)
        )
    return AnthropicConfig.model_validate({k: v for k, v in vars(config).items() if v is not None})


def _to_anthropic_thinking(config: AnthropicConfig) -> dict[str, Any] | None:
    """Build Anthropic's thinking object from the flat fields; None sends nothing.

    AnthropicConfig.check_merged already guarantees 'enabled' has a budget.
    Fields the mode doesn't use are left out rather than rejected, because
    they're usually inherited from another config layer (rule 2 in
    AnthropicConfig's docstring): 'disabled' sends only the type, and
    'adaptive' sends no budget.
    """
    mode = config.thinking_mode()
    if mode is None:
        return None
    if mode == 'disabled':
        return {'type': 'disabled'}
    result: dict[str, Any] = {}
    if config.thinking_display is not None:
        result['display'] = config.thinking_display
    result['type'] = mode
    if mode == 'enabled':
        result['budget_tokens'] = config.thinking_budget
    return result


def _to_anthropic_output_config(config: AnthropicConfig) -> dict[str, Any] | None:
    """Build Anthropic's output_config from effort and task_budget; None sends nothing."""
    result: dict[str, Any] = {}
    if config.effort is not None:
        result['effort'] = config.effort
    if config.task_budget is not None:
        result['task_budget'] = {'type': 'tokens', 'total': config.task_budget}
    return result or None


# Body fields Genkit builds from the request. `extra` can't set them: the
# schema can't see inside the passthrough, and overwriting them silently would
# replace the model the action resolved (pin one with `version`), the
# conversation, the streaming mode, or the structured-output format Genkit
# merges into output_config (effort= and task_budget= still work). `betas` is
# the header Genkit sends from the declared setting, not a body field.
# `tool_choice` is left out on purpose: extra={'tool_choice': {...}} is how a
# caller sends a shape Genkit's option lacks, such as {'type': 'tool', ...}.
_MANAGED_BODY_FIELDS = ('model', 'messages', 'system', 'tools', 'stream', 'output_config', 'betas')
_CLIENT_SETTING_FIELDS = ('timeout', 'extra_headers', 'extra_query', 'extra_body')

# Genkit's tool_choice values and the Anthropic tool_choice type each maps to.
_TOOL_CHOICE_TYPES = {'auto': 'auto', 'required': 'any', 'none': 'none'}


def _effective_tool_choice(request: ModelRequest) -> str | None:
    """The request's tool_choice, with 'required' relaxed to 'auto' once tools have answered.

    'required' forces the first tool call of a user turn. Keeping it after the
    tool results forbids a text answer, so the run loops until max_turns. If any
    message after the most recent model turn carries a tool response, later
    turns may answer.
    """
    choice = request.tool_choice
    if choice != 'required':
        return choice
    saw_tool_response = False
    for msg in reversed(request.messages):
        if msg.role == Role.MODEL:
            return 'auto' if saw_tool_response else choice
        if msg.role == Role.TOOL or any(p.tool_response is not None for p in msg.content):
            saw_tool_response = True
    return choice


def _to_anthropic_tool_choice(tool_choice: str | None, disable_parallel_tool_use: bool) -> dict[str, Any] | None:
    """Translate Genkit's tool_choice into Anthropic's object; None sends nothing.

    Anthropic carries disable_parallel_tool_use only inside tool_choice, so
    the flag alone sends {'type': 'auto', ...}, the API's default with tools.
    The 'none' variant has no such field.
    """
    if tool_choice is None:
        return {'type': 'auto', 'disable_parallel_tool_use': True} if disable_parallel_tool_use else None
    choice: dict[str, Any] = {'type': _TOOL_CHOICE_TYPES[tool_choice]}
    if disable_parallel_tool_use and tool_choice != 'none':
        choice['disable_parallel_tool_use'] = True
    return choice


def _merge_config_extra(params: dict[str, Any], extra: dict[str, Any] | None) -> None:
    """Send ``config.extra`` verbatim through ``extra_body``, after every declared field.

    The SDK merges ``extra_body`` over the JSON body, so a key in ``extra``
    wins over the same key built from a declared field.
    """
    if not extra:
        return
    for field in _CLIENT_SETTING_FIELDS:
        if field in extra:
            raise GenkitError(
                status='INVALID_ARGUMENT',
                message=(
                    f'anthropic: {field!r} is a client setting, not a request field; '
                    "pass it as Anthropic(client_options={'timeout': ..., 'default_headers': ...})"
                ),
            )
    for field in _MANAGED_BODY_FIELDS:
        if field in extra:
            if field == 'betas':
                message = "anthropic: extra field 'betas' cannot be set from extra; use the declared betas setting"
            elif field == 'model':
                message = (
                    "anthropic: extra field 'model' is built by Genkit from the action "
                    'and cannot be set from config; pin a model with version'
                )
            else:
                message = (
                    f'anthropic: extra field {field!r} is built by Genkit from the request '
                    'and cannot be set from config'
                )
            raise GenkitError(status='INVALID_ARGUMENT', message=message)
    extra_body = dict(extra)
    if 'tools' not in params:
        extra_body.pop('tool_choice', None)
    if extra_body:
        params['extra_body'] = extra_body


def _request_betas(default_betas: Sequence[str], config: AnthropicConfig) -> list[str]:
    """The backend's default beta headers plus any that a set beta-only field needs."""
    headers = list(default_betas)
    if config.task_budget is not None and TASK_BUDGET_BETA not in headers:
        headers.append(TASK_BUDGET_BETA)
    return headers


class AnthropicModel:
    """Represents an Anthropic language model for use with Genkit.

    Encapsulates interaction logic for a specific Claude model,
    enabling its use within Genkit for generative tasks.

    Supports:
        - Prompt caching via ``cache_control`` metadata on content parts
        - PDF and plain-text document input via ``DocumentBlockParam``
        - Extended thinking via ``thinking`` config parameter
        - Tool use / function calling
    """

    def __init__(
        self,
        model_name: str,
        client: ClaudeClient,
        default_api_version: Literal['stable', 'beta'] | None = None,
        default_betas: Sequence[str] = (),
        api_model_id: str | None = None,
    ) -> None:
        """Initialize Anthropic model.

        The client arrives ready to send: the backend has already picked its
        credential, so this class only maps requests and responses.

        Args:
            model_name: Name of the Anthropic model.
            client: SDK client for the backend serving the model.
            default_api_version: Default API surface when a request does not
                provide an explicit ``apiVersion``.
            default_betas: Beta headers sent on beta-surface calls that don't
                pass their own ``betas``. Backends differ in which betas they
                offer, so none are assumed.
            api_model_id: The id sent as ``model``. Defaults to the catalog's
                pinned Anthropic API id; other backends name models their own way.
        """
        model_info = get_model_info(model_name)
        self._model_info = model_info
        self.model_name = api_model_id or (model_info.versions[0] if model_info.versions else model_name)
        self.client = client
        self._default_api_version = default_api_version
        self._default_betas = tuple(default_betas)

    async def generate(self, request: ModelRequest, ctx: ModelContext | None = None) -> ModelResponse:
        """Generate response from Anthropic.

        Args:
            request: Generation request.
            ctx: Action run context for streaming.

        Returns:
            Generated response.
        """
        client = self.client
        # A config that fails validation, a bad thinking budget, or a malformed
        # data URI is caller input, so retry skips it. Pydantic's
        # ValidationError is a ValueError.
        try:
            config = _normalize_config(request.config)
            # The merged config: every layer and middleware edit is in. Rules
            # that span fields are judged here and only here.
            config.check_merged()
            use_beta = self._uses_beta_api(config)
            params = self._build_params(request, config=config, use_beta=use_beta)
        except ValueError as e:
            raise GenkitError(status='INVALID_ARGUMENT', message=str(e), cause=e) from e
        streaming = ctx and ctx.is_streaming
        wrapped_tools = _wrapped_tool_names(request)

        logger.debug('Anthropic generate request', model=self.model_name, streaming=bool(streaming))

        try:
            if streaming:
                assert ctx is not None  # streaming requires ctx
                response = await self._generate_streaming(
                    params, ctx, client=client, use_beta=use_beta, wrapped_tools=wrapped_tools
                )
            else:
                active_client = cast(Any, client)
                messages_client = active_client.beta.messages if use_beta else active_client.messages
                response = await messages_client.create(**params)
        except APIError as error:
            raise _from_anthropic_error(error) from error
        # The SDK wraps httpx failures only while sending; a connection that
        # drops while the stream is being read comes out raw.
        except httpx.TimeoutException as error:
            raise provider_error(error, status='DEADLINE_EXCEEDED') from error
        except (httpx.NetworkError, httpx.RemoteProtocolError) as error:
            raise provider_error(error, status='UNAVAILABLE') from error

        logger.debug(
            'Anthropic raw API response',
            model=self.model_name,
            stop_reason=str(response.stop_reason),
            content_blocks=len(response.content),
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

        content = self._to_genkit_content(response.content, wrapped_tools=wrapped_tools)
        content = maybe_strip_fences(request, content)

        response_message = Message(role=Role.MODEL, content=content)
        basic_usage = GenerationUsage.from_messages(request.messages, response_message)

        finish_reason_map: dict[str, FinishReason] = {
            'compaction': FinishReason.OTHER,
            'end_turn': FinishReason.STOP,
            'max_tokens': FinishReason.LENGTH,
            'model_context_window_exceeded': FinishReason.LENGTH,
            'pause_turn': FinishReason.OTHER,
            'refusal': FinishReason.BLOCKED,
            'stop_sequence': FinishReason.STOP,
            'tool_use': FinishReason.STOP,
        }
        stop_reason_str = str(response.stop_reason) if response.stop_reason else ''
        finish_reason = finish_reason_map.get(stop_reason_str, FinishReason.UNKNOWN)

        # Build usage with cache-aware token counts.
        usage = self._build_usage(response, basic_usage)

        return ModelResponse(
            message=response_message,
            usage=usage,
            finish_reason=finish_reason,
        )

    def _build_usage(self, response: AnthropicMessage, basic_usage: GenerationUsage) -> GenerationUsage:
        """Build usage stats including cache read/write token counts.

        Delegates to :func:`utils.build_cache_usage` for the actual
        construction.

        Args:
            response: The Anthropic API response.
            basic_usage: Basic character/image usage from message content.

        Returns:
            GenerationUsage with token and character counts.
        """
        raw_creation: object = getattr(response.usage, 'cache_creation_input_tokens', None)
        raw_read: object = getattr(response.usage, 'cache_read_input_tokens', None)
        return build_cache_usage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            basic_usage=basic_usage,
            cache_creation_input_tokens=(
                raw_creation if isinstance(raw_creation, int) and not isinstance(raw_creation, bool) else 0
            ),
            cache_read_input_tokens=raw_read if isinstance(raw_read, int) and not isinstance(raw_read, bool) else 0,
        )

    def _uses_beta_api(self, config: AnthropicConfig) -> bool:
        """Whether this request should use the Anthropic beta API surface.

        An explicit per-request API version takes precedence. Otherwise, any
        beta-only field selects the beta surface so a request-level feature is
        not suppressed by a plugin-wide default. Requests without either use
        the plugin default, falling back to stable.
        """
        if config.api_version is not None:
            return config.api_version == 'beta'
        if config.beta_only_fields():
            return True
        return self._default_api_version == 'beta'

    def _build_params(
        self,
        request: ModelRequest,
        config: AnthropicConfig | None = None,
        use_beta: bool | None = None,
    ) -> dict[str, Any]:
        """Build Anthropic API parameters."""
        config = config or _normalize_config(request.config)
        if use_beta is None:
            use_beta = self._uses_beta_api(config)
        # Only the fields create() takes as is; a new config field stays out
        # of the request until it's listed here or built below.
        params = config.model_dump(include=set(AnthropicConfig.CREATE_KWARGS), exclude_none=True)
        extra = config.extra
        max_tokens = config.max_output_tokens if config.max_output_tokens is not None else DEFAULT_MAX_OUTPUT_TOKENS
        betas = config.betas
        disable_parallel_tool_use = bool(config.disable_parallel_tool_use)

        params['model'] = config.version or self.model_name
        params['messages'] = self._to_anthropic_messages(request.messages, wrapped_tools=_wrapped_tool_names(request))
        params['max_tokens'] = max_tokens

        if use_beta:
            # An explicit betas list replaces the defaults, including the one a field brings.
            beta_headers = betas if betas is not None else _request_betas(self._default_betas, config)
            # The Python SDK serializes [] as an empty anthropic-beta header,
            # which the API rejects. Omit the kwarg to request no beta headers.
            if beta_headers:
                params['betas'] = beta_headers

        thinking = _to_anthropic_thinking(config)
        if thinking is not None:
            params['thinking'] = thinking

        output_config = _to_anthropic_output_config(config)
        if output_config is not None:
            params['output_config'] = output_config

        if config.user_id is not None:
            params['metadata'] = {'user_id': config.user_id}

        system = self._extract_system(request.messages)

        # Handle JSON output constraint
        if request.output_format == 'json':
            use_native = (
                request.output_schema is not None
                and bool(request.output_constrained)
                and self._supports_constrained(bool(request.tools))
            )
            if use_native:
                assert request.output_schema is not None
                # Use native structured outputs via output_config.
                output_config = params.get('output_config') or {}
                params['output_config'] = {
                    **output_config,
                    'format': {
                        'type': 'json_schema',
                        'schema': _to_anthropic_schema(request.output_schema),
                    },
                }
            else:
                # Fall back to system prompt instruction.
                instruction = '\n\nOutput valid JSON. Do not wrap the JSON in markdown code fences.'
                if request.output_schema is not None:
                    schema_str = json.dumps(request.output_schema, indent=2)
                    instruction += f'\n\nFollow this JSON schema:\n{schema_str}'
                if isinstance(system, list):
                    system = [*system, {'type': 'text', 'text': instruction.lstrip()}]
                else:
                    system = (system or '') + instruction

        if system:
            params['system'] = system

        if request.tools:
            thinking_mode = config.thinking_mode()
            if (
                request.tool_choice == 'required'
                and thinking_mode in ('enabled', 'adaptive')
                and 'thinking' not in (extra or {})
                and 'tool_choice' not in (extra or {})
            ):
                # Anthropic: tool use with thinking supports tool_choice auto or none only.
                raise GenkitError(
                    status='INVALID_ARGUMENT',
                    message=(
                        f"anthropic: thinking='{thinking_mode}' only supports tool_choice='auto' or 'none', "
                        "not 'required'"
                    ),
                )
            params['tools'] = [
                {
                    'name': t.name,
                    'description': t.description,
                    'input_schema': _to_tool_input_schema(t.input_schema),
                }
                for t in request.tools
            ]
            tool_choice = _to_anthropic_tool_choice(_effective_tool_choice(request), disable_parallel_tool_use)
            if tool_choice is not None:
                params['tool_choice'] = tool_choice

        _merge_config_extra(params, extra)
        return params

    def _supports_constrained(self, has_tools: bool) -> bool:
        """Return whether this model supports native constrained output."""
        supports = self._model_info.supports
        constrained = supports.constrained if supports else None
        if constrained is None or constrained == ConstrainedSupport.NONE:
            return False
        return constrained != ConstrainedSupport.NO_TOOLS or not has_tools

    async def _generate_streaming(
        self,
        params: dict[str, Any],
        ctx: ModelContext,
        client: object | None = None,
        use_beta: bool = False,
        wrapped_tools: frozenset[str] = frozenset(),
    ) -> AnthropicMessage:
        """Handle streaming generation.

        Processes Anthropic streaming events including text deltas,
        thinking deltas, redacted thinking blocks, and tool-use blocks.
        Tool-use blocks arrive as:

        1. ``content_block_start`` with ``content_block.type == 'tool_use'``
        2. Zero or more ``content_block_delta`` with ``delta.type == 'input_json_delta'``
        3. ``content_block_stop``

        We track in-progress tool calls and emit a
        :class:`ModelResponseChunk` containing the tool request when
        the block finishes.
        """
        # Track in-progress tool-use blocks by index.
        pending_tools: dict[int, dict[str, Any]] = {}

        active_client = cast(Any, client or self.client)
        messages_client = active_client.beta.messages if use_beta else active_client.messages

        async with messages_client.stream(**params) as stream:
            async for chunk in stream:
                if chunk.type == 'content_block_start' and hasattr(chunk, 'content_block'):
                    block = chunk.content_block
                    if getattr(block, 'type', None) == 'tool_use':
                        idx = getattr(chunk, 'index', None)
                        if idx is not None:
                            pending_tools[idx] = {
                                'id': getattr(block, 'id', ''),
                                'name': getattr(block, 'name', ''),
                                'input_json': '',
                            }
                    elif getattr(block, 'type', None) == 'redacted_thinking' and hasattr(block, 'data'):
                        # Redacted thinking arrives complete in the start event; no deltas follow.
                        ctx.send_chunk(
                            ModelResponseChunk(
                                role=Role.MODEL,
                                index=0,
                                content=[Part.from_custom({'redactedThinking': block.data})],  # pyright: ignore[reportAttributeAccessIssue]
                            )
                        )

                elif chunk.type == 'content_block_delta' and hasattr(chunk, 'delta'):
                    delta = chunk.delta
                    if getattr(delta, 'type', None) == 'text_delta' and hasattr(delta, 'text'):
                        ctx.send_chunk(
                            ModelResponseChunk(
                                role=Role.MODEL,
                                index=0,
                                content=[Part.from_text(str(delta.text))],  # pyright: ignore[reportAttributeAccessIssue]
                            )
                        )
                    elif getattr(delta, 'type', None) == 'thinking_delta' and hasattr(delta, 'thinking'):
                        ctx.send_chunk(
                            ModelResponseChunk(
                                role=Role.MODEL,
                                index=0,
                                content=[Part.from_reasoning(str(delta.thinking))],  # pyright: ignore[reportAttributeAccessIssue]
                            )
                        )
                    # signature_delta is intentionally not streamed. The signature
                    # is recovered from the final message via _to_genkit_content.
                    elif getattr(delta, 'type', None) == 'input_json_delta' and hasattr(delta, 'partial_json'):
                        idx = getattr(chunk, 'index', None)
                        if idx is not None and idx in pending_tools:
                            pending_tools[idx]['input_json'] += delta.partial_json  # pyright: ignore[reportAttributeAccessIssue]

                elif chunk.type == 'content_block_stop':
                    idx = getattr(chunk, 'index', None)
                    if idx is not None and idx in pending_tools:
                        tool_info = pending_tools.pop(idx)
                        tool_input: object = {}
                        if tool_info['input_json']:
                            try:
                                tool_input = json.loads(tool_info['input_json'])
                            except (json.JSONDecodeError, TypeError):
                                tool_input = tool_info['input_json']
                        ctx.send_chunk(
                            ModelResponseChunk(
                                role=Role.MODEL,
                                index=0,
                                content=[
                                    Part(
                                        tool_request=ToolRequest(
                                            ref=tool_info['id'],
                                            name=tool_info['name'],
                                            input=_from_tool_input(tool_info['name'], tool_input, wrapped_tools),
                                        )
                                    )
                                ],
                            )
                        )

            return cast(AnthropicMessage, await stream.get_final_message())

    def _extract_system(self, messages: list[Message]) -> str | list[dict[str, Any]] | None:
        """Extract system prompt from messages.

        Text from every system message is kept, in order. System messages with
        no text are skipped. Without ``cache_control`` metadata the text is
        joined by blank lines into one string. If any text part carries
        ``cache_control``, a list of text blocks is returned instead, so the
        marker reaches the API.
        """
        parts = [part for msg in messages if msg.role == Role.SYSTEM for part in msg.content if part.text is not None]
        if any(get_cache_control(part) for part in parts):
            blocks: list[dict[str, Any]] = []
            for part in parts:
                if not part.text:
                    continue
                block: dict[str, Any] = {'type': 'text', 'text': part.text}
                cache_meta = get_cache_control(part)
                if cache_meta:
                    block['cache_control'] = cache_meta
                blocks.append(block)
            return blocks or None
        system_texts = []
        for msg in messages:
            if msg.role == Role.SYSTEM:
                text = ''.join(part.text for part in msg.content if part.text is not None)
                if text:
                    system_texts.append(text)
        return '\n\n'.join(system_texts) if system_texts else None

    def _to_anthropic_messages(
        self, messages: list[Message], wrapped_tools: frozenset[str] = frozenset()
    ) -> list[dict[str, Any]]:
        """Convert Genkit messages to Anthropic format.

        Handles text, media (images), tool use/result, and document
        (PDF/plain-text) content parts. Applies ``cache_control``
        metadata when present on a part's metadata. An earlier call to a tool
        in ``wrapped_tools`` goes back as ``{'input': ...}``, the shape it was
        declared with.
        """
        result = []
        for msg in messages:
            if msg.role == Role.SYSTEM:
                continue
            role = 'assistant' if msg.role == Role.MODEL else 'user'
            content: list[dict[str, Any]] = []
            for part in msg.content:
                block = self._to_anthropic_block(part)
                if block is not None and block['type'] == 'tool_use' and block['name'] in wrapped_tools:
                    block['input'] = {_TOOL_INPUT_FIELD: block['input']}
                if block is not None:
                    # Apply cache_control from part metadata if present; the API
                    # rejects it on thinking blocks.
                    cache_meta = get_cache_control(part)
                    if cache_meta and block['type'] not in ('thinking', 'redacted_thinking'):
                        block['cache_control'] = cache_meta
                    content.append(block)
            result.append({'role': role, 'content': content})
        return result

    def _to_anthropic_block(self, part: Part) -> dict[str, Any] | None:
        """Convert a single Genkit content part to an Anthropic content block.

        Handles reasoning, redacted thinking, text, media (images + PDFs),
        tool requests, and tool responses.

        Args:
            part: A message content part.

        Returns:
            An Anthropic content block dict, or None if unrecognized.
        """
        reasoning = part.reasoning
        # Claude can sign a thinking block with empty text, and a tool-use turn
        # must start with it, so signed empty reasoning is kept.
        if reasoning is not None:
            # Claude only accepts thinking it signed. Unsigned reasoning, such as
            # history from a model that signs nothing, is dropped, the same as on
            # Bedrock's Claude path.
            signature = get_thinking_signature(part)
            if not signature:
                return None
            return {'type': 'thinking', 'thinking': reasoning, 'signature': signature}

        redacted_thinking = get_redacted_thinking_data(part)
        if redacted_thinking is not None:
            return {'type': 'redacted_thinking', 'data': redacted_thinking}

        if part.text is not None:
            return {'type': 'text', 'text': part.text}
        if part.media is not None:
            return to_anthropic_media(part)
        if part.tool_request is not None:
            return {
                'type': 'tool_use',
                'id': part.tool_request.ref,
                'name': part.tool_request.name,
                'input': part.tool_request.input,
            }
        if part.tool_response is not None:
            return {
                'type': 'tool_result',
                'tool_use_id': part.tool_response.ref,
                'content': str(part.tool_response.output),
            }
        return None

    def _to_genkit_content(self, content_blocks: list[Any], wrapped_tools: frozenset[str] = frozenset()) -> list[Part]:
        """Convert Anthropic response to Genkit format."""
        parts = []
        for block in content_blocks:
            if block.type == 'text':
                parts.append(Part.from_text(block.text))
            elif block.type == 'tool_use':
                parts.append(
                    Part(
                        tool_request=ToolRequest(
                            ref=block.id,
                            name=block.name,
                            input=_from_tool_input(block.name, block.input, wrapped_tools),
                        )
                    )
                )
            elif block.type == 'thinking':
                signature = getattr(block, 'signature', None)
                parts.append(
                    Part.from_reasoning(block.thinking, metadata={'thoughtSignature': signature} if signature else None)
                )
            elif block.type == 'redacted_thinking':
                parts.append(Part.from_custom({'redactedThinking': block.data}))
        return parts
