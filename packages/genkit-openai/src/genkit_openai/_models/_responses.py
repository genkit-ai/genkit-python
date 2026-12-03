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

"""OpenAI Responses API model for the OpenAI plugin.

Request bodies are built as dicts and responses are read from ``to_dict()``.

Part metadata that round-trips through history:

- ``itemId``: the output item a text, reasoning or tool request part came from.
- ``encryptedContent``: a reasoning item's encrypted reasoning, on its first part.
- ``annotations``: a text part's citations.
- ``responsesItem`` (in ``Part.custom``): an output item with no Genkit part
  kind (hosted tool calls, refusals), sent back as is.
- ``responseId`` (message metadata): the response a model turn came from.

See: https://platform.openai.com/docs/api-reference/responses/create
"""

import base64
import json
import mimetypes
from collections.abc import Callable
from enum import Enum
from typing import Any, cast

from genkit_openai._models._model import (
    OpenAIModel,
    _effective_tool_choice,
    _strict_tool_parameters,
    _token_count,
    _unwrap_tool_inputs,
    _unwrapped_args_text,
    _wrap_tool_inputs,
    _wrapped_tool_names,
)
from genkit_openai._models._model_info import returns_encrypted_reasoning
from genkit_openai._models._utils import (
    OPENAI_CALL_ERRORS,
    check_extra_body,
    check_hosted_tools,
    parse_data_uri_content_type,
    reraise_openai_error,
    status_for_error_code,
)
from genkit_openai._typing import OpenAIConfig, ReasoningEffort
from openai import AsyncOpenAI
from openai.lib._pydantic import _ensure_strict_json_schema

from genkit import FinishReason, GenkitError, Message, ModelResponse, ModelResponseChunk, Part, Role, get_logger
from genkit.model import GenerationUsage, ModelContext, ModelRequest, ToolRequest

logger = get_logger(__name__)

ITEM_ID = 'itemId'
ENCRYPTED_CONTENT = 'encryptedContent'
ANNOTATIONS = 'annotations'
RESPONSES_ITEM = 'responsesItem'
RESPONSE_ID = 'responseId'

# OpenAIConfig fields only Chat Completions takes.
_CHAT_ONLY_FIELDS = (
    'stop_sequences',
    'n',
    'frequency_penalty',
    'presence_penalty',
    'logit_bias',
    'logprobs',
    'seed',
    'response_format',
    'modalities',
    'audio',
    'prediction',
    'stream_options',
    'web_search_options',
    'stream',
)

# OpenAIConfig fields sent under the same name.
_PASSTHROUGH_FIELDS = (
    'max_output_tokens',
    'temperature',
    'top_p',
    'parallel_tool_calls',
    'service_tier',
    'metadata',
    'safety_identifier',
    'prompt_cache_key',
    'prompt_cache_retention',
    'top_logprobs',
    'previous_response_id',
)

# Body fields Genkit builds from the request or config; ``extra`` can't set them.
_MANAGED_BODY_FIELDS = (
    'model',
    'input',
    'instructions',
    'tools',
    'tool_choice',
    'stream',
    'background',
    'conversation',
    'previous_response_id',
    'store',
)
_MANAGED_FIELD_HINTS = {
    'model': 'pin a model with version',
    'previous_response_id': 'set previous_response_id in config',
    'store': 'set store in config',
    'tools': 'pass server-run tools in config tools',
}

_ENCRYPTED_REASONING_INCLUDE = 'reasoning.encrypted_content'
_LOGPROBS_INCLUDE = 'message.output_text.logprobs'

_IMAGE_SIGNATURES = (
    (b'\x89PNG\r\n\x1a\n', 'image/png'),
    (b'\xff\xd8\xff', 'image/jpeg'),
    (b'GIF8', 'image/gif'),
)


def _invalid(message: str) -> GenkitError:
    return GenkitError(status='INVALID_ARGUMENT', message=f'OpenAI plugin: {message}')


def _as_dict(value: object) -> dict[str, Any]:
    """An SDK model or a mapping as a plain dict of the fields the server sent."""
    if isinstance(value, dict):
        return cast(dict[str, Any], value)
    to_dict = getattr(value, 'to_dict', None)
    if callable(to_dict):
        return cast(dict[str, Any], to_dict(warnings=False))
    return {}


# Request side


def _media_mime(url: str, content_type: str | None) -> str:
    declared = content_type or parse_data_uri_content_type(url)
    return declared.split(';', 1)[0].strip().lower()


def _user_media_content(url: str, content_type: str | None) -> dict[str, Any]:
    mime = _media_mime(url, content_type)
    if not mime or mime.startswith('image/'):
        return {'type': 'input_image', 'image_url': url, 'detail': 'auto'}
    if mime.startswith(('audio/', 'video/')):
        raise _invalid(f'the Responses API does not take {mime} input.')
    if url.startswith('data:'):
        extension = mimetypes.guess_extension(mime) or ''
        return {'type': 'input_file', 'filename': f'input{extension}', 'file_data': url}
    return {'type': 'input_file', 'file_url': url}


def _is_data(part: Part) -> bool:
    if part.data is not None:
        return True
    return (
        'data' in part.model_fields_set
        and part.custom is None
        and part.text is None
        and part.media is None
        and part.reasoning is None
        and part.tool_request is None
        and part.tool_response is None
        and part.resource is None
    )


def _tool_output(output: object) -> str:
    return output if isinstance(output, str) else json.dumps(output)


def _function_call_output(part: Part) -> dict[str, Any]:
    response = part.tool_response
    assert response is not None
    return {'type': 'function_call_output', 'call_id': response.ref or '', 'output': _tool_output(response.output)}


def _responses_item(part: Part) -> dict[str, Any] | None:
    item = (part.custom or {}).get(RESPONSES_ITEM)
    return dict(cast(dict[str, Any], item)) if isinstance(item, dict) else None


def _user_items(message: Message, role: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    content: list[dict[str, Any]] = []

    def flush() -> None:
        if content:
            items.append({'role': role, 'content': list(content)})
            content.clear()

    for part in message.content:
        if part.text is not None:
            content.append({'type': 'input_text', 'text': part.text})
        elif part.media is not None:
            content.append(_user_media_content(part.media.url, part.media.content_type))
        elif _is_data(part):
            content.append({'type': 'input_text', 'text': json.dumps(part.data)})
        elif part.tool_response is not None:
            flush()
            items.append(_function_call_output(part))
        elif (item := _responses_item(part)) is not None:
            flush()
            items.append(item)
    flush()
    return items


def _message_item(item_id: str | None, entries: list[dict[str, Any]]) -> dict[str, Any]:
    if item_id is None:
        return {'role': 'assistant', 'content': ''.join(e.get('text') or e.get('refusal') or '' for e in entries)}
    return {'type': 'message', 'id': item_id, 'role': 'assistant', 'status': 'completed', 'content': entries}


def _image_generation_item(part: Part, item: dict[str, Any]) -> dict[str, Any]:
    assert part.media is not None
    url = part.media.url
    result = url.split(',', 1)[1] if url.startswith('data:') and ',' in url else url
    return {k: item[k] for k in ('id', 'type', 'status') if k in item} | {'result': result}


def _model_items(message: Message, *, store: bool) -> list[dict[str, Any]]:
    """Input items replaying one model turn."""
    items: list[dict[str, Any]] = []
    text_id: str | None = None
    text_entries: list[dict[str, Any]] = []
    reasoning: dict[str, Any] | None = None

    def flush_text() -> None:
        nonlocal text_id
        if text_entries:
            items.append(_message_item(text_id, list(text_entries)))
            text_entries.clear()
        text_id = None

    def flush_reasoning() -> None:
        nonlocal reasoning
        if reasoning is not None:
            items.append(reasoning)
            reasoning = None

    for part in message.content:
        metadata = part.metadata or {}
        item_id = metadata.get(ITEM_ID)
        item_id = item_id if isinstance(item_id, str) and item_id else None
        if part.text is not None or _is_data(part):
            flush_reasoning()
            text = part.text if part.text is not None else json.dumps(part.data)
            if text_entries and item_id != text_id:
                flush_text()
            text_id = item_id
            entry: dict[str, Any] = {'type': 'output_text', 'text': text}
            if item_id is not None:
                annotations = metadata.get(ANNOTATIONS)
                entry['annotations'] = annotations if isinstance(annotations, list) else []
            text_entries.append(entry)
            continue
        flush_text()
        if part.reasoning is not None:
            if item_id is None:
                continue
            if reasoning is None or reasoning['id'] != item_id:
                flush_reasoning()
                reasoning = {'type': 'reasoning', 'id': item_id, 'summary': []}
            if part.reasoning:
                reasoning['summary'].append({'type': 'summary_text', 'text': part.reasoning})
            encrypted = metadata.get(ENCRYPTED_CONTENT)
            if isinstance(encrypted, str) and encrypted and 'encrypted_content' not in reasoning:
                reasoning['encrypted_content'] = encrypted
            continue
        flush_reasoning()
        if part.tool_request is not None:
            request = part.tool_request
            call: dict[str, Any] = {
                'type': 'function_call',
                'call_id': request.ref or '',
                'name': request.name,
                'arguments': json.dumps(request.input),
            }
            if item_id is not None:
                call['id'] = item_id
            items.append(call)
        elif part.media is not None:
            item = _responses_item(part)
            if item is None or item.get('type') != 'image_generation_call':
                raise _invalid('a model turn can carry media only as an image the model generated.')
            items.append(_image_generation_item(part, item))
        elif (item := _responses_item(part)) is not None:
            items.append(item)
    flush_text()
    flush_reasoning()
    if not store:
        items = _stateless_turn([i for i in items if i.get('type') != 'image_generation_call'])
    return items


def _stateless_turn(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Without stored state, a turn whose reasoning can't be replayed loses its item ids."""
    if not any(i.get('type') == 'reasoning' and 'encrypted_content' not in i for i in items):
        return items
    out: list[dict[str, Any]] = []
    for item in items:
        kind = item.get('type')
        if kind == 'reasoning' and 'encrypted_content' not in item:
            continue
        if kind == 'message':
            out.append(_message_item(None, cast(list[dict[str, Any]], item['content'])))
        elif kind == 'function_call':
            out.append({k: v for k, v in item.items() if k != 'id'})
        else:
            out.append(item)
    return out


def _system_text(message: Message) -> str:
    texts: list[str] = []
    for part in message.content:
        if part.text is None:
            raise _invalid('system messages can carry only text.')
        texts.append(part.text)
    return '\n\n'.join(texts)


def to_responses_input(
    messages: list[Message], *, store: bool, previous_response_id: str | None = None
) -> tuple[str | None, list[dict[str, Any]]]:
    """The ``instructions`` and ``input`` items for a request's messages.

    Leading system messages become ``instructions``; later ones are developer
    messages. With ``previous_response_id`` matching a model turn's
    ``responseId``, only the messages after that turn are sent.
    """
    leading = 0
    while leading < len(messages) and messages[leading].role == Role.SYSTEM:
        leading += 1
    instructions = '\n\n'.join(_system_text(m) for m in messages[:leading]) or None
    rest = messages[leading:]
    if previous_response_id:
        for index in range(len(rest) - 1, -1, -1):
            if rest[index].role == Role.MODEL and (rest[index].metadata or {}).get(RESPONSE_ID) == previous_response_id:
                rest = rest[index + 1 :]
                break

    items: list[dict[str, Any]] = []
    for message in rest:
        if message.role == Role.SYSTEM:
            items.append({'role': 'developer', 'content': _system_text(message)})
        elif message.role == Role.MODEL:
            items.extend(_model_items(message, store=store))
        else:
            items.extend(_user_items(message, 'user'))
    return instructions, items


def _function_tools(request: ModelRequest) -> list[dict[str, Any]]:
    return [
        {
            'type': 'function',
            'name': tool.name,
            'description': tool.description or '',
            'parameters': _strict_tool_parameters(tool),
            'strict': True,
        }
        for tool in request.tools or []
    ]


def _text_format(request: ModelRequest) -> dict[str, Any] | None:
    if not request.output_format:
        return None
    if request.output_format != 'json':
        return {'type': 'text'}
    schema = request.output_schema
    if not schema:
        return {'type': 'json_object'}
    return {
        'type': 'json_schema',
        'name': schema.get('title', 'Response'),
        'schema': _ensure_strict_json_schema(schema, path=(), root=schema),
        'strict': True,
    }


def _merge_include(*sources: object) -> list[str]:
    merged: list[str] = []
    for source in sources:
        if isinstance(source, list):
            for value in cast(list[object], source):
                if isinstance(value, str) and value not in merged:
                    merged.append(value)
    return merged


def _value(value: object) -> object:
    return value.value if isinstance(value, Enum) else value


def build_responses_body(
    model: str, request: ModelRequest, config: OpenAIConfig, *, route_reason: str | None = None
) -> dict[str, Any]:
    """The JSON body for ``responses.create()``.

    Args:
        model: The model id the action was resolved with.
        request: The Genkit request.
        config: The request's config.
        route_reason: Why the call went to the Responses API without
            ``transport='responses'``, added to config errors.
    """
    for field in _CHAT_ONLY_FIELDS:
        if getattr(config, field) is not None:
            because = f' This request went to the Responses API because {route_reason}.' if route_reason else ''
            raise _invalid(f"{field} is a Chat Completions setting; the Responses API doesn't take it.{because}")
    if config.reasoning_effort == ReasoningEffort.MAX:
        raise _invalid(
            "reasoning_effort='max' is Mistral's; OpenAI's API stops at 'xhigh'. For another host "
            "that takes it, pass extra={'reasoning': {'effort': 'max'}}."
        )
    wire_model = config.model or config.version or model
    store = bool(config.store)
    wrapped = _wrapped_tool_names(request.tools)
    messages = _wrap_tool_inputs(request.messages, wrapped) if wrapped else request.messages
    instructions, items = to_responses_input(messages, store=store, previous_response_id=config.previous_response_id)

    body: dict[str, Any] = {'model': wire_model, 'input': items}
    if instructions is not None:
        body['instructions'] = instructions
    for field in _PASSTHROUGH_FIELDS:
        value = getattr(config, field)
        if value is not None:
            body[field] = _value(value)
    body['store'] = store

    reasoning: dict[str, Any] = {}
    if config.reasoning_effort is not None:
        reasoning['effort'] = _value(config.reasoning_effort)
    if config.reasoning_summary is not None:
        reasoning['summary'] = config.reasoning_summary
    text: dict[str, Any] = {}
    if (text_format := _text_format(request)) is not None:
        text['format'] = text_format
    if config.verbosity is not None:
        text['verbosity'] = _value(config.verbosity)

    tools = _function_tools(request)
    if config.tools:
        tools.extend(check_hosted_tools(config.tools))
    if tools:
        body['tools'] = tools
        if tool_choice := _effective_tool_choice(request):
            body['tool_choice'] = tool_choice

    include: list[str] = []
    if not store and returns_encrypted_reasoning(wire_model):
        include.append(_ENCRYPTED_REASONING_INCLUDE)
    if config.top_logprobs is not None:
        include.append(_LOGPROBS_INCLUDE)

    extra = (
        check_extra_body(
            config.extra, managed=_MANAGED_BODY_FIELDS, label='openai responses', hints=_MANAGED_FIELD_HINTS
        )
        if config.extra
        else {}
    )
    if 'include' in extra:
        include = _merge_include(include, extra.pop('include'))
    for key, merged in (('reasoning', reasoning), ('text', text)):
        override = extra.pop(key, None)
        if isinstance(override, dict):
            merged.update(cast(dict[str, Any], override))
        elif override is not None:
            body[key] = override
            merged.clear()
    if reasoning:
        body['reasoning'] = reasoning
    if text:
        body['text'] = text
    if include:
        body['include'] = include
    body.update(extra)
    return body


# Response side

_INCOMPLETE_REASONS: dict[str, FinishReason] = {
    'max_output_tokens': FinishReason.LENGTH,
    'content_filter': FinishReason.BLOCKED,
}


def _image_mime(result: str, output_format: object) -> str:
    try:
        head = base64.b64decode(result[:24] + '=' * (-len(result[:24]) % 4))
    except ValueError:
        head = b''
    for signature, mime in _IMAGE_SIGNATURES:
        if head.startswith(signature):
            return mime
    if head[:4] == b'RIFF' and head[8:12] == b'WEBP':
        return 'image/webp'
    if isinstance(output_format, str) and output_format:
        return f'image/{output_format}'
    return 'image/png'


def _reasoning_parts(item: dict[str, Any]) -> list[Part]:
    metadata: dict[str, Any] = {}
    if isinstance(item.get('id'), str):
        metadata[ITEM_ID] = item['id']
    encrypted = item.get('encrypted_content')
    summaries = [
        s['text']
        for s in cast(list[dict[str, Any]], item.get('summary') or [])
        if isinstance(s, dict) and isinstance(s.get('text'), str) and s['text']
    ]
    if not summaries:
        summaries = ['']
    parts: list[Part] = []
    for index, summary in enumerate(summaries):
        part_metadata = dict(metadata)
        if index == 0 and isinstance(encrypted, str) and encrypted:
            part_metadata[ENCRYPTED_CONTENT] = encrypted
        parts.append(Part.from_reasoning(summary, metadata=part_metadata or None))
    return parts


def _message_parts(item: dict[str, Any]) -> tuple[list[Part], str | None]:
    """A message item's text parts, or one custom part and the refusal text when it refused."""
    content = cast(list[dict[str, Any]], item.get('content') or [])
    refusals = [c.get('refusal') for c in content if c.get('type') == 'refusal']
    if refusals:
        refusal = ''.join(r for r in refusals if isinstance(r, str))
        return [Part.from_custom({RESPONSES_ITEM: item})], refusal or 'The model refused to answer.'
    parts: list[Part] = []
    for entry in content:
        if entry.get('type') != 'output_text' or not isinstance(entry.get('text'), str):
            continue
        metadata: dict[str, Any] = {}
        if isinstance(item.get('id'), str):
            metadata[ITEM_ID] = item['id']
        annotations = entry.get('annotations')
        if isinstance(annotations, list) and annotations:
            metadata[ANNOTATIONS] = annotations
        parts.append(Part.from_text(entry['text'], metadata=metadata or None))
    return parts, None


def _function_call_part(item: dict[str, Any], *, lenient: bool) -> Part:
    arguments = item.get('arguments') or ''
    try:
        args: object = json.loads(arguments) if arguments else {}
    except ValueError:
        if not lenient:
            raise
        args = arguments
    metadata = {ITEM_ID: item['id']} if isinstance(item.get('id'), str) else None
    return Part(
        tool_request=ToolRequest(ref=item.get('call_id') or None, name=item.get('name') or '', input=args),
        metadata=metadata,
    )


def _image_part(item: dict[str, Any]) -> Part:
    result = item.get('result')
    rest = {k: v for k, v in item.items() if k != 'result'}
    if not isinstance(result, str) or not result:
        return Part.from_custom({RESPONSES_ITEM: rest})
    mime = _image_mime(result, item.get('output_format'))
    return Part.from_media(f'data:{mime};base64,{result}', content_type=mime).model_copy(
        update={'custom': {RESPONSES_ITEM: rest}}
    )


def _usage(usage: object) -> GenerationUsage:
    if not isinstance(usage, dict):
        return GenerationUsage()
    usage = cast(dict[str, Any], usage)
    input_details = usage.get('input_tokens_details') or {}
    output_details = usage.get('output_tokens_details') or {}
    return GenerationUsage(
        input_tokens=_token_count(usage.get('input_tokens')),
        output_tokens=_token_count(usage.get('output_tokens')),
        total_tokens=_token_count(usage.get('total_tokens')),
        thoughts_tokens=_token_count(output_details.get('reasoning_tokens')),
        cached_content_tokens=_token_count(input_details.get('cached_tokens')),
    )


def _finish_state(response: dict[str, Any]) -> tuple[FinishReason, str | None]:
    status = response.get('status')
    if status == 'failed':
        error = response.get('error')
        error = cast(dict[str, Any], error) if isinstance(error, dict) else {}
        message = error.get('message')
        message = message if isinstance(message, str) and message else 'The response failed.'
        raise GenkitError(status=status_for_error_code(error.get('code')), message=message)
    if status == 'incomplete':
        reason = (response.get('incomplete_details') or {}).get('reason')
        finish = _INCOMPLETE_REASONS.get(reason or '', FinishReason.OTHER)
        return finish, None if finish is not FinishReason.OTHER else f'Response incomplete: {reason or "unknown"}.'
    if status == 'cancelled':
        return FinishReason.OTHER, 'Response cancelled.'
    return FinishReason.STOP, None


def from_response(response: dict[str, Any], request: ModelRequest) -> ModelResponse:
    """A Genkit response from a Responses API response dict."""
    finish_reason, finish_message = _finish_state(response)
    lenient = finish_reason is FinishReason.LENGTH
    content: list[Part] = []
    for item in cast(list[dict[str, Any]], response.get('output') or []):
        kind = item.get('type')
        if kind == 'reasoning':
            content.extend(_reasoning_parts(item))
        elif kind == 'message':
            parts, refusal = _message_parts(item)
            content.extend(parts)
            if refusal is not None:
                finish_reason, finish_message = FinishReason.BLOCKED, refusal
        elif kind == 'function_call':
            content.append(_function_call_part(item, lenient=lenient))
        elif kind == 'image_generation_call':
            content.append(_image_part(item))
        else:
            content.append(Part.from_custom({RESPONSES_ITEM: item}))

    if not content and finish_reason is FinishReason.STOP:
        raise GenkitError(status='INTERNAL', message='The Responses API returned a completed response with no output.')

    response_id = response.get('id')
    message = Message(
        role=Role.MODEL,
        content=content,
        metadata={RESPONSE_ID: response_id} if isinstance(response_id, str) else None,
    )
    message = _unwrap_tool_inputs(message, _wrapped_tool_names(request.tools))
    custom = {k: response[k] for k in ('id', 'model', 'status') if isinstance(response.get(k), str)}
    return ModelResponse(
        request=request,
        message=message,
        finish_reason=finish_reason,
        finish_message=finish_message,
        usage=_usage(response.get('usage')),
        custom=custom or None,
        raw=response,
    )


_TERMINAL_EVENTS = frozenset({'response.completed', 'response.incomplete', 'response.failed'})


class OpenAIResponsesModel:
    """Calls an OpenAI model through the Responses API."""

    def __init__(
        self,
        model: str,
        client: AsyncOpenAI,
        *,
        route_reason: str | None = None,
    ) -> None:
        """Initializes the model.

        Args:
            model: The model id the action was resolved with.
            client: The client the call goes through.
            route_reason: Why the call went to the Responses API without
                ``transport='responses'``, added to config errors.
        """
        self._model = model
        self._client = client
        self._route_reason = route_reason

    async def generate(self, request: ModelRequest, ctx: ModelContext) -> ModelResponse:
        """Run the request through ``responses.create()``, streaming when the caller streams."""
        try:
            config = OpenAIModel._normalize_config(request.config or {})
            request.config = config
            body = build_responses_body(self._model, request, config, route_reason=self._route_reason)
            if ctx.is_streaming:
                return await self._generate_stream(request, body, ctx.send_chunk)
            return await self._generate(request, body)
        except OPENAI_CALL_ERRORS as e:
            reraise_openai_error(e)

    async def _create(self, body: dict[str, Any], *, stream: bool) -> Any:  # noqa: ANN401
        rest = dict(body)
        model = rest.pop('model')
        items = rest.pop('input')
        kwargs: dict[str, Any] = {'model': model, 'input': items}
        if stream:
            kwargs['stream'] = True
        if rest:
            kwargs['extra_body'] = rest
        logger.debug('OpenAI responses request', model=model, streaming=stream)
        return await cast(Any, self._client.responses).create(**kwargs)

    async def _generate(self, request: ModelRequest, body: dict[str, Any]) -> ModelResponse:
        response = await self._create(body, stream=False)
        return from_response(_as_dict(response), request)

    async def _generate_stream(
        self, request: ModelRequest, body: dict[str, Any], send_chunk: Callable[[ModelResponseChunk], None]
    ) -> ModelResponse:
        stream = await self._create(body, stream=True)
        wrapped = _wrapped_tool_names(request.tools)
        calls: dict[int, dict[str, Any]] = {}
        terminal: dict[str, Any] | None = None

        def send(part: Part) -> None:
            send_chunk(ModelResponseChunk(role=Role.MODEL, content=[part]))

        async with stream:
            async for raw_event in stream:
                event = _as_dict(raw_event)
                kind = event.get('type')
                if kind == 'response.output_text.delta':
                    if delta := event.get('delta'):
                        send(Part.from_text(delta))
                elif kind == 'response.reasoning_summary_text.delta':
                    if delta := event.get('delta'):
                        send(Part.from_reasoning(delta))
                elif kind == 'response.output_item.added':
                    item = event.get('item') or {}
                    if item.get('type') == 'function_call':
                        calls[event.get('output_index', len(calls))] = {
                            'name': item.get('name') or '',
                            'call_id': item.get('call_id') or None,
                            'arguments': '',
                        }
                elif kind == 'response.function_call_arguments.delta':
                    call = calls.get(event.get('output_index', -1))
                    delta = event.get('delta') or ''
                    if call is None or not delta:
                        continue
                    call['arguments'] += delta
                    if call['name'] not in wrapped:
                        send(Part.from_tool_request(call['name'], input=delta, ref=call['call_id']))
                elif kind == 'response.output_item.done':
                    item = event.get('item') or {}
                    if item.get('type') == 'image_generation_call' and item.get('result'):
                        send(_image_part(item))
                    elif item.get('type') == 'function_call':
                        call = calls.get(event.get('output_index', -1))
                        if call is not None and not call['arguments'] and isinstance(item.get('arguments'), str):
                            call['arguments'] = item['arguments']
                            if call['arguments'] and call['name'] not in wrapped:
                                send(Part.from_tool_request(call['name'], input=call['arguments'], ref=call['call_id']))
                elif kind in _TERMINAL_EVENTS:
                    terminal = event.get('response') or {}
                elif kind == 'error':
                    message = event.get('message')
                    raise GenkitError(
                        status=status_for_error_code(event.get('code')),
                        message=message if isinstance(message, str) and message else 'The response stream failed.',
                    )

        if terminal is None:
            raise GenkitError(status='INTERNAL', message='The Responses API stream ended before the response finished.')

        result = from_response(terminal, request)
        held = [c for c in calls.values() if c['name'] in wrapped]
        if held:
            send_chunk(
                ModelResponseChunk(
                    role=Role.MODEL,
                    content=[
                        Part.from_tool_request(c['name'], input=_unwrapped_args_text(c['arguments']), ref=c['call_id'])
                        for c in held
                    ],
                )
            )
        return result
