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

"""OpenAI models served over the Responses API (``/v1/responses``)."""

import copy
import enum
import re
from collections.abc import Callable
from typing import Any, Final, cast

from genkit_openai._models._model import (
    OpenAIModel,
    _effective_tool_choice,
    _is_wrapped_tool_schema,
    _strict_view,
    _token_count,
    _unwrap_output,
    _unwrap_tool_inputs,
    _unwrapped_args_text,
    _wrap_tool_inputs,
    _wrap_tool_schema,
    _wrapped_tool_names,
)
from genkit_openai._models._output_root import OutputStreamUnwrapper, has_object_root, wrap_schema_root
from genkit_openai._models._responses_items import (
    OPENAI_METADATA_KEY,
    Item,
    chain_point,
    image_part,
    input_from_messages,
    parts_from_output,
)
from genkit_openai._models._transport import is_non_streaming, is_reasoning_model
from genkit_openai._models._utils import (
    OPENAI_CALL_ERRORS,
    check_extra_body,
    error_status,
    reraise_openai_error,
)
from genkit_openai._typing import OpenAIConfig
from openai import AsyncOpenAI
from openai.lib._pydantic import _ensure_strict_json_schema

from genkit import FinishReason, GenkitError, Message, ModelResponse, ModelResponseChunk, Part, Role, get_logger
from genkit.model import GenerationUsage, ModelContext, ModelRequest, ModelSupports, ToolDefinition, ToolRequest
from genkit.plugin_api import StatusName

logger = get_logger(__name__)

# Body fields Genkit builds from the request or a declared field, so extra can't set them.
_MANAGED_BODY_FIELDS = (
    'model',
    'input',
    'tools',
    'tool_choice',
    'stream',
    'background',
    'previous_response_id',
    'store',
)
_MANAGED_FIELD_HINTS = {
    'model': 'pin a model with version',
    'tools': 'pass built-in tools in config tools',
    'previous_response_id': 'set previous_response_id',
    'store': 'set store',
}

# Declared fields the Responses API takes under the same name.
_FORWARDED_FIELDS = (
    'temperature',
    'top_p',
    'max_output_tokens',
    'parallel_tool_calls',
    'metadata',
    'service_tier',
    'safety_identifier',
    'prompt_cache_key',
    'prompt_cache_retention',
    'top_logprobs',
)

# Chat Completions fields with no Responses counterpart. They are not sent.
CHAT_ONLY_FIELDS: Final = (
    'frequency_penalty',
    'presence_penalty',
    'logit_bias',
    'logprobs',
    'prediction',
    'stream_options',
    'top_k',
)

# Chat Completions fields that set where the reply stops, its format or modalities, how many replies
# come back, whether sampling repeats, or whether the model searches the web. The Responses API takes
# none of them from config (its text.format comes from the request's output format), so a value other
# than the one mapped here, which asks for nothing beyond the Responses default, raises INVALID_ARGUMENT.
REFUSED_CHAT_FIELDS: Final[dict[str, object]] = {
    'stop_sequences': [],
    'response_format': None,
    'n': 1,
    'seed': None,
    'modalities': ['text'],
    'audio': None,
    'web_search_options': None,
}

_INCOMPLETE_REASONS: dict[str, FinishReason] = {
    'max_output_tokens': FinishReason.LENGTH,
    'content_filter': FinishReason.BLOCKED,
}


def _plain(value: object) -> object:
    """An enum config value as its string, so it serializes into the request body."""
    return value.value if isinstance(value, enum.Enum) else value


def _function_tool(tool: ToolDefinition) -> dict[str, Any]:
    parameters: dict[str, Any] = copy.deepcopy(tool.input_schema or {'type': 'object', 'properties': {}})
    if _is_wrapped_tool_schema(parameters):
        parameters = _wrap_tool_schema(parameters)
    parameters = _ensure_strict_json_schema(parameters, path=(), root=parameters)
    return {
        'type': 'function',
        'name': tool.name,
        'description': tool.description or '',
        'parameters': parameters,
        'strict': True,
    }


def _usage(usage: dict[str, Any] | None) -> GenerationUsage:
    if not usage:
        return GenerationUsage()
    input_details = cast(dict[str, Any], usage.get('input_tokens_details') or {})
    output_details = cast(dict[str, Any], usage.get('output_tokens_details') or {})
    return GenerationUsage(
        input_tokens=usage.get('input_tokens'),
        output_tokens=usage.get('output_tokens'),
        total_tokens=usage.get('total_tokens'),
        thoughts_tokens=_token_count(output_details.get('reasoning_tokens')),
        cached_content_tokens=_token_count(input_details.get('cached_tokens')),
        cache_write_tokens=_token_count(input_details.get('cache_write_tokens')),
    )


_LOGPROBS_INCLUDE = 'message.output_text.logprobs'
# An unstored reasoning item can only be replayed with its encrypted content. Only reasoning models take it.
_ENCRYPTED_REASONING_INCLUDE = 'reasoning.encrypted_content'

# text.format names take letters, digits, '_' and '-', up to 64 characters.
_FORMAT_NAME_DISALLOWED = re.compile(r'[^A-Za-z0-9_-]+')
_FORMAT_NAME_MAX_LENGTH = 64
_DEFAULT_FORMAT_NAME = 'Response'


def _format_name(title: object) -> str:
    """The ``text.format`` name for a schema title, such as ``Page_Dish`` for ``Page[Dish]``."""
    if not isinstance(title, str):
        return _DEFAULT_FORMAT_NAME
    name = _FORMAT_NAME_DISALLOWED.sub('_', title).strip('_')[:_FORMAT_NAME_MAX_LENGTH]
    return name or _DEFAULT_FORMAT_NAME


def _failure_status(code: object) -> StatusName:
    if code == 'vector_store_timeout':
        return 'DEADLINE_EXCEEDED'
    if isinstance(code, str) and (code == 'invalid_prompt' or 'image' in code):
        return 'INVALID_ARGUMENT'
    return error_status(code, None) or 'UNKNOWN'


def _failure(code: object, message: object) -> GenkitError:
    return GenkitError(
        status=_failure_status(code),
        message=message if isinstance(message, str) and message else 'The response failed.',
    )


class OpenAIResponsesModel:
    """An OpenAI model served over the Responses API."""

    def __init__(self, model: str, client: AsyncOpenAI, *, supports: ModelSupports | None = None) -> None:
        """Initializes the model.

        Args:
            model: The action's model id.
            client: The client the call goes through, already carrying its key.
            supports: The action's advertised capabilities. ``'json'`` in
                ``supports.output`` (or no entry) means schema-less JSON mode is sent.
        """
        self._model = model
        self._client = client
        self._supports = supports

    def _wire_model(self, config: OpenAIConfig) -> str:
        return config.model or config.version or self._model

    def _output_format(self, request: ModelRequest, config: OpenAIConfig) -> tuple[dict[str, Any] | None, bool]:
        """The ``text.format`` to send, and whether the output schema goes out wrapped."""
        if request.output_format != 'json':
            return None, False
        schema = request.output_schema
        if not schema:
            outputs = self._supports.output if self._supports is not None else None
            return ({'type': 'json_object'} if outputs is None or 'json' in outputs else None), False
        strict = config.strict if config.strict is not None else True
        wrapped = not has_object_root(_strict_view(schema) if strict else schema)
        sent = copy.deepcopy(wrap_schema_root(schema) if wrapped else schema)
        if strict:
            sent = _ensure_strict_json_schema(sent, path=(), root=sent)
        name = _format_name(schema.get('title'))
        return {'type': 'json_schema', 'name': name, 'schema': sent, 'strict': strict}, wrapped

    def _body(self, request: ModelRequest, config: OpenAIConfig) -> tuple[dict[str, Any], bool]:
        """The request body, and whether the output schema went out wrapped."""
        if config.stream is not None:
            raise GenkitError(
                status='INVALID_ARGUMENT',
                message='stream is not a Responses API setting; call generate_stream() to stream.',
            )
        if request.tool_choice not in (None, 'auto', 'required', 'none'):
            raise GenkitError(status='INVALID_ARGUMENT', message=f'Unknown tool_choice {request.tool_choice!r}.')
        if config.strict is True and not (request.output_format == 'json' and request.output_schema):
            raise GenkitError(
                status='INVALID_ARGUMENT',
                message="strict=True needs output_format='json' and an output_schema",
            )
        extra = dict(config.extra or {})
        if extra:
            check_extra_body(extra, managed=_MANAGED_BODY_FIELDS, label='openai', hints=_MANAGED_FIELD_HINTS)
            for name, kind, noun in (
                ('instructions', str, 'a string'),
                ('reasoning', dict, 'an object'),
                ('text', dict, 'an object'),
                ('include', list, 'a list'),
            ):
                if extra.get(name) is not None and not isinstance(extra[name], kind):
                    raise GenkitError(status='INVALID_ARGUMENT', message=f"openai: extra field '{name}' must be {noun}")
            text_extra = extra.get('text')
            if isinstance(text_extra, dict) and 'format' in text_extra:
                raise GenkitError(
                    status='INVALID_ARGUMENT',
                    message=(
                        "openai: extra field 'text.format' is built by Genkit from the request's output format "
                        'and cannot be set from config'
                    ),
                )
        refused = [name for name, same in REFUSED_CHAT_FIELDS.items() if getattr(config, name) not in (None, same)]
        if refused:
            names = ', '.join(cast(str, OpenAIConfig.model_fields[name].alias) for name in refused)
            hint = (
                "; call generate() with output_format='json' instead, plus an output_schema for a fixed shape"
                if 'response_format' in refused
                else ''
            )
            raise GenkitError(status='INVALID_ARGUMENT', message=f"{names} can't be sent to the Responses API{hint}")
        dropped = [name for name in CHAT_ONLY_FIELDS if getattr(config, name) is not None]
        if dropped:
            logger.debug('Chat Completions fields not sent to the Responses API', fields=dropped)

        messages = request.messages
        previous_response_id: str | None = None
        if config.previous_response_id is not None and config.store is False:
            raise GenkitError(
                status='INVALID_ARGUMENT',
                message='previous_response_id needs a stored response to chain to; leave store unset or set it true.',
            )
        chained_after = -1
        if config.previous_response_id is not None:
            point = chain_point(messages, config.previous_response_id)
            chained_after, previous_response_id = point or (-1, config.previous_response_id)
        store = config.store if config.store is not None else previous_response_id is not None

        wrapped_tools = _wrapped_tool_names(request.tools)
        if wrapped_tools:
            messages = _wrap_tool_inputs(messages, wrapped_tools)
        instructions, items = input_from_messages(messages, stateless=not store, chained_after=chained_after)

        body: dict[str, Any] = {'model': self._wire_model(config), 'input': items, 'store': store}
        extra_instructions = extra.pop('instructions', None)
        joined = [text for text in (instructions, extra_instructions) if text]
        if joined:
            body['instructions'] = '\n\n'.join(joined)
        if previous_response_id is not None:
            body['previous_response_id'] = previous_response_id
        for name in _FORWARDED_FIELDS:
            value = getattr(config, name)
            if value is not None:
                body[name] = _plain(value)

        reasoning = dict(cast(dict[str, Any], extra.pop('reasoning', None) or {}))
        if config.reasoning_effort is not None:
            reasoning['effort'] = _plain(config.reasoning_effort)
        if config.reasoning_summary is not None:
            reasoning['summary'] = config.reasoning_summary
        if reasoning:
            body['reasoning'] = reasoning

        text = dict(cast(dict[str, Any], extra.pop('text', None) or {}))
        if config.verbosity is not None:
            text['verbosity'] = _plain(config.verbosity)
        text_format, wraps_output = self._output_format(request, config)
        if text_format is not None:
            text['format'] = text_format
        if text:
            body['text'] = text

        include = [_LOGPROBS_INCLUDE] if config.top_logprobs is not None else []
        if not store and is_reasoning_model(body['model']):
            include.append(_ENCRYPTED_REASONING_INCLUDE)
        for value in extra.pop('include', None) or []:
            if value not in include:
                include.append(value)
        if include:
            body['include'] = include

        tools = [_function_tool(t) for t in request.tools or []] + list(config.tools or [])
        if tools:
            body['tools'] = tools
            tool_choice = _effective_tool_choice(request)
            if tool_choice:
                body['tool_choice'] = tool_choice

        body.update(extra)
        return body, wraps_output

    def _to_model_response(
        self, response: dict[str, Any], request: ModelRequest, *, wraps_output: bool, stored: bool
    ) -> ModelResponse:
        status = response.get('status')
        if status == 'failed':
            error = cast(dict[str, Any], response.get('error') or {})
            raise _failure(error.get('code'), error.get('message'))
        if status in ('queued', 'in_progress'):
            raise GenkitError(status='INTERNAL', message=f'The response is still {status}.')

        output = cast(list[Item], response.get('output') or [])
        parts, refusal = parts_from_output(output, response_completed=status in (None, 'completed'))
        message = _unwrap_tool_inputs(Message(role=Role.MODEL, content=parts), _wrapped_tool_names(request.tools))
        # Text beside any function_call item is a preamble.
        if wraps_output and not any(item.get('type') == 'function_call' for item in output):
            message = _unwrap_output(message)

        finish_message: str | None = None
        if refusal is not None:
            finish_reason, finish_message = FinishReason.BLOCKED, refusal
        elif status == 'incomplete':
            reason = cast(dict[str, Any], response.get('incomplete_details') or {}).get('reason')
            finish_reason = _INCOMPLETE_REASONS.get(reason or '', FinishReason.OTHER)
            if finish_reason is FinishReason.OTHER:
                finish_message = f'Response incomplete: {reason}'
        elif status == 'completed':
            finish_reason = FinishReason.STOP
        elif status == 'cancelled':
            finish_reason, finish_message = FinishReason.ABORTED, 'Response cancelled.'
        else:
            finish_reason = FinishReason.OTHER
        if not message.content and finish_reason is FinishReason.STOP:
            raise ValueError('Unable to determine content part')

        recorded: dict[str, Any] = {'responseId': response.get('id'), 'stored': stored}
        previous_response_id = response.get('previous_response_id')
        if isinstance(previous_response_id, str) and previous_response_id:
            recorded['previousResponseId'] = previous_response_id
        return ModelResponse(
            request=request,
            message=message.model_copy(update={'metadata': {OPENAI_METADATA_KEY: recorded}}),
            finish_reason=finish_reason,
            finish_message=finish_message,
            usage=_usage(cast(dict[str, Any] | None, response.get('usage'))),
            raw=response,
        )

    async def _create(self, body: dict[str, Any], *, stream: bool) -> Any:  # noqa: ANN401
        # The body rides in extra_body so every field is sent whatever keywords the installed SDK declares.
        rest = dict(body)
        model = rest.pop('model')
        items = rest.pop('input')
        if stream:
            return await self._client.responses.create(model=model, input=items, stream=True, extra_body=rest)
        return await self._client.responses.create(model=model, input=items, extra_body=rest)

    async def _generate(self, request: ModelRequest, body: dict[str, Any], wraps_output: bool) -> ModelResponse:
        response = await self._create(body, stream=False)
        return self._to_model_response(
            response.to_dict(mode='json', warnings=False), request, wraps_output=wraps_output, stored=body['store']
        )

    async def _generate_stream(
        self,
        request: ModelRequest,
        body: dict[str, Any],
        wraps_output: bool,
        callback: Callable[[ModelResponseChunk], None],
    ) -> ModelResponse:
        stream = await self._create(body, stream=True)
        wrapped = _wrapped_tool_names(request.tools)
        unwrapper = OutputStreamUnwrapper() if wraps_output else None
        calls: dict[int, dict[str, str]] = {}
        final: dict[str, Any] | None = None

        async with stream:
            async for event_object in stream:
                event = cast(dict[str, Any], event_object.to_dict(mode='json', warnings=False))
                event_type = event.get('type')
                parts: list[Part] = []
                if event_type == 'response.output_text.delta':
                    delta = event.get('delta') or ''
                    if unwrapper is None:
                        parts.append(Part(text=delta))
                    elif chunk_text := unwrapper.push(delta):
                        parts.append(Part(text=chunk_text))
                elif event_type == 'response.reasoning_summary_text.delta':
                    parts.append(Part(reasoning=event.get('delta') or ''))
                elif event_type == 'response.output_item.added':
                    item = cast(dict[str, Any], event.get('item') or {})
                    if item.get('type') == 'function_call':
                        calls[event.get('output_index', len(calls))] = {
                            'name': item.get('name') or '',
                            'call_id': item.get('call_id') or '',
                            'arguments': '',
                        }
                        if unwrapper is not None and (held_text := unwrapper.pass_through()):
                            parts.append(Part(text=held_text))
                elif event_type == 'response.function_call_arguments.delta':
                    call = calls.get(event.get('output_index', -1))
                    if call is not None:
                        fragment = event.get('delta') or ''
                        call['arguments'] += fragment
                        if call['name'] not in wrapped:
                            parts.append(
                                Part(tool_request=ToolRequest(ref=call['call_id'], name=call['name'], input=fragment))
                            )
                elif event_type == 'response.output_item.done':
                    item = cast(dict[str, Any], event.get('item') or {})
                    call = calls.get(event.get('output_index', -1))
                    if item.get('type') == 'image_generation_call' and isinstance(item.get('result'), str):
                        parts.append(image_part(item))
                    elif item.get('type') == 'function_call' and call is not None and not call['arguments']:
                        call['arguments'] = item.get('arguments') or ''
                        if call['arguments'] and call['name'] not in wrapped:
                            parts.append(
                                Part(
                                    tool_request=ToolRequest(
                                        ref=call['call_id'], name=call['name'], input=call['arguments']
                                    )
                                )
                            )
                elif event_type in ('response.completed', 'response.incomplete', 'response.failed'):
                    final = cast(dict[str, Any], event.get('response') or {})
                elif event_type == 'error':
                    raise _failure(event.get('code'), event.get('message'))
                if parts:
                    callback(ModelResponseChunk(role=Role.MODEL, content=parts))

        if final is None:
            raise GenkitError(status='UNAVAILABLE', message='The response stream ended before a terminal event.')
        result = self._to_model_response(final, request, wraps_output=wraps_output, stored=body['store'])
        if unwrapper is not None and (rest := unwrapper.flush()):
            callback(ModelResponseChunk(role=Role.MODEL, content=[Part(text=rest)]))
        requested = {
            part.tool_request.ref
            for part in (result.message.content if result.message is not None else [])
            if part.tool_request is not None
        }
        held = [c for c in calls.values() if c['name'] in wrapped and c['call_id'] in requested]
        if held:
            callback(
                ModelResponseChunk(
                    role=Role.MODEL,
                    content=[
                        Part(
                            tool_request=ToolRequest(
                                ref=c['call_id'], name=c['name'], input=_unwrapped_args_text(c['arguments'])
                            )
                        )
                        for c in held
                    ],
                )
            )
        return result

    async def generate(self, request: ModelRequest, ctx: ModelContext) -> ModelResponse:
        """Run ``request`` on the Responses API, streaming when the caller streams.

        Args:
            request: The request containing messages and configurations.
            ctx: The context of the action run.

        Returns:
            The model's response.
        """
        try:
            config = OpenAIModel._normalize_config(request.config or {})
            request.config = config
            body, wraps_output = self._body(request, config)
            if not ctx.is_streaming:
                return await self._generate(request, body, wraps_output)
            if is_non_streaming(self._wire_model(config)):
                response = await self._generate(request, body, wraps_output)
                if response.message is not None and response.message.content:
                    ctx.send_chunk(ModelResponseChunk(role=Role.MODEL, content=response.message.content))
                return response
            return await self._generate_stream(request, body, wraps_output, ctx.send_chunk)
        except OPENAI_CALL_ERRORS as e:
            reraise_openai_error(e)
