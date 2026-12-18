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

"""Responses API items to Genkit parts and back.

Each part made from an output item keeps that item, without the content the
part holds, at ``metadata['openai']['item']`` (the envelope). Replay rebuilds
the item from the envelope plus the part's current content, so an edited part
sends its edit and fields the plugin does not know survive.

Items are wire JSON dicts. The OpenAI SDK's typed objects misread item types
it does not know, so nothing here reads them.
"""

import base64
import binascii
import copy
import json
import mimetypes
import re
from typing import Any, Final, TypeAlias, cast
from urllib.parse import urlsplit

from genkit_openai._models._utils import parse_data_uri_content_type

from genkit import GenkitError, Media, Message, Part, Role, get_logger
from genkit.model import ToolRequest

logger = get_logger(__name__)

Item: TypeAlias = dict[str, Any]

OPENAI_METADATA_KEY: Final = 'openai'

# Items that ask the caller to act (run a command, approve a call). Genkit has no part that can answer them.
CALLER_ACTION_ITEM_TYPES: Final = frozenset({
    'computer_call',
    'local_shell_call',
    'shell_call',
    'apply_patch_call',
    'mcp_approval_request',
    'custom_tool_call',
})

# Items that carry what the caller sends, not what the model produced.
_INPUT_ONLY_ITEM_TYPES: Final = frozenset({
    'function_call_output',
    'custom_tool_call_output',
    'computer_call_output',
    'local_shell_call_output',
    'shell_call_output',
    'apply_patch_call_output',
    'mcp_approval_response',
    'item_reference',
    'compaction_trigger',
    'configuration_update',
})


def _openai_metadata(holder: Part | Message) -> dict[str, Any]:
    value = (holder.metadata or {}).get(OPENAI_METADATA_KEY)
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


def envelope(part: Part) -> Item | None:
    """The stored item envelope of ``part``, or None when it has none."""
    item = _openai_metadata(part).get('item')
    if isinstance(item, dict) and isinstance(cast(Item, item).get('type'), str):
        return cast(Item, item)
    return None


def _metadata(item: Item, annotations: list[Any] | None = None) -> dict[str, Any]:
    openai: dict[str, Any] = {'item': item}
    if annotations:
        openai['annotations'] = annotations
    return {OPENAI_METADATA_KEY: openai}


def _without(item: Item, *keys: str) -> Item:
    return {k: copy.deepcopy(v) for k, v in item.items() if k not in keys}


def _custom_part(item: Item) -> Part:
    return Part(custom={OPENAI_METADATA_KEY: {'type': item['type']}}, metadata=_metadata(copy.deepcopy(item)))


def _message_parts(item: Item, refusals: list[str]) -> list[Part]:
    parts: list[Part] = []
    for entry in item.get('content') or []:
        entry = cast(dict[str, Any], entry)
        own = {**_without(item, 'content'), 'content': [_without(entry, 'text', 'annotations')]}
        if entry.get('type') == 'output_text':
            parts.append(Part(text=entry.get('text') or '', metadata=_metadata(own, entry.get('annotations'))))
        elif entry.get('type') == 'refusal':
            refusals.append(entry.get('refusal') or '')
        else:
            own['content'] = [copy.deepcopy(entry)]
            parts.append(Part(custom={OPENAI_METADATA_KEY: {'type': 'message'}}, metadata=_metadata(own)))
    return parts


def _reasoning_parts(item: Item) -> list[Part]:
    summary = cast(list[dict[str, Any]], item.get('summary') or [])
    if not summary:
        return [_custom_part(item)]
    return [
        Part(
            reasoning=entry.get('text') or '',
            metadata=_metadata({**_without(item, 'summary'), 'summary': [_without(entry, 'text')]}),
        )
        for entry in summary
    ]


def _reject_constant(name: str) -> object:
    raise ValueError(f'{name} is not JSON')


def _function_call_part(item: Item, *, response_completed: bool) -> Part:
    tool_input: object = None
    executable = response_completed and item.get('status') in (None, 'completed')
    if executable:
        try:
            raw_args = item.get('arguments')
            tool_input = json.loads(
                '{}' if raw_args is None or raw_args == '' else raw_args, parse_constant=_reject_constant
            )
        except (ValueError, TypeError):
            executable = False
    # Genkit runs every tool request, so a cut-off or malformed call must not become one.
    if not executable:
        return _custom_part(item)
    return Part(
        tool_request=ToolRequest(ref=item.get('call_id'), name=item.get('name') or '', input=tool_input),
        metadata=_metadata(_without(item, 'name', 'arguments')),
    )


_IMAGE_SIGNATURES: Final = (
    (b'\x89PNG\r\n\x1a\n', 'image/png'),
    (b'\xff\xd8\xff', 'image/jpeg'),
    (b'GIF8', 'image/gif'),
)


def _image_type(result: str, output_format: object) -> str:
    """The generated image's type from its leading bytes, else ``output_format``, else png."""
    head_b64 = result[:24]
    try:
        head = base64.b64decode(head_b64 + '=' * (-len(head_b64) % 4))
    except (binascii.Error, ValueError):
        head = b''
    for signature, content_type in _IMAGE_SIGNATURES:
        if head.startswith(signature):
            return content_type
    if head[:4] == b'RIFF' and head[8:12] == b'WEBP':
        return 'image/webp'
    return f'image/{output_format}' if isinstance(output_format, str) and output_format else 'image/png'


def has_image(item: Item) -> bool:
    """Whether ``item`` is an ``image_generation_call`` with a non-empty base64 ``result``."""
    result = item.get('result')
    return item.get('type') == 'image_generation_call' and isinstance(result, str) and bool(result)


def image_part(item: Item) -> Part:
    """A media part for a finished ``image_generation_call`` item, with its envelope."""
    content_type = _image_type(item['result'], item.get('output_format'))
    return Part(
        media=Media(url=f'data:{content_type};base64,{item["result"]}', content_type=content_type),
        metadata=_metadata(_without(item, 'result')),
    )


def parts_from_output(output: list[Item], *, response_completed: bool) -> tuple[list[Part], str | None]:
    """Genkit parts for a response's ``output`` items, in order, and the refusal text if the model refused.

    A function call becomes a tool request only when it and its response
    completed and its arguments are strict JSON; otherwise it becomes a custom part.

    Args:
        output: The response's ``output`` items.
        response_completed: The response's status is ``completed``.

    Raises:
        GenkitError: UNIMPLEMENTED for an item that asks the caller to act.
    """
    parts: list[Part] = []
    refusals: list[str] = []
    for item in output:
        item_type = item.get('type')
        if item_type in CALLER_ACTION_ITEM_TYPES:
            raise GenkitError(
                status='UNIMPLEMENTED',
                message=f'The model returned a {item_type} item, which the Genkit OpenAI plugin cannot handle.',
            )
        if item_type == 'message':
            parts.extend(_message_parts(item, refusals))
        elif item_type == 'reasoning':
            parts.extend(_reasoning_parts(item))
        elif item_type == 'function_call':
            parts.append(_function_call_part(item, response_completed=response_completed))
        elif has_image(item):
            parts.append(image_part(item))
        else:
            parts.append(_custom_part(item))
    return parts, '\n'.join(refusals) if refusals else None


def _response_id(message: Message) -> str | None:
    if message.role != Role.MODEL:
        return None
    response_id = _openai_metadata(message).get('responseId')
    return response_id if isinstance(response_id, str) and response_id else None


def _is_stored(message: Message) -> bool:
    return _openai_metadata(message).get('stored') is True


def chain_point(messages: list[Message], previous_response_id: str | None) -> tuple[int, str] | None:
    """Where a chained request continues, as a message index and a ``responseId``.

    Without ``previous_response_id``, the request chains on the newest model
    message from a stored response. With it, the chain starts at the newest
    model message whose ``responseId`` is ``previous_response_id``, or that
    comes from a stored response whose ``previousResponseId`` is
    ``previous_response_id``. It continues at the newest model message from a
    stored response from that message on, else at that message with
    ``previous_response_id``. None when no model message matches.
    """

    def newest_stored(start: int) -> tuple[int, str] | None:
        for index in range(len(messages) - 1, start - 1, -1):
            response_id = _response_id(messages[index])
            if response_id is not None and _is_stored(messages[index]):
                return index, response_id
        return None

    def matches(message: Message) -> bool:
        response_id = _response_id(message)
        return response_id is not None and (
            response_id == previous_response_id
            or (_is_stored(message) and _openai_metadata(message).get('previousResponseId') == previous_response_id)
        )

    if previous_response_id is None:
        return newest_stored(0)
    start = next((i for i in range(len(messages) - 1, -1, -1) if matches(messages[i])), None)
    if start is None:
        return None
    return newest_stored(start) or (start, previous_response_id)


def _text_of(message: Message, role: str) -> str:
    texts: list[str] = []
    for part in message.content:
        if part.text is None:
            raise GenkitError(
                status='INVALID_ARGUMENT', message=f'A {role} message on the Responses API takes only text.'
            )
        texts.append(part.text)
    return ''.join(texts)


def _base64_data_type(url: str) -> str:
    """The bare media type of a base64 data URL, or ``''`` if ``url`` is not one."""
    header, comma, body = url.partition(',')
    if not (comma and body and header.startswith('data:') and header.endswith(';base64')):
        return ''
    return header.removeprefix('data:').split(';', 1)[0].strip().lower()


def _tool_content(part: Part) -> str | dict[str, Any]:
    """A tool response's content part as text for its output, or as input content for the user item after it.

    Images, media with no type and base64 PDFs are input content; a base64 ``text/*`` file is decoded into the
    output, and any other media is replaced by a note saying it was left out.
    """
    if part.text is not None:
        return part.text
    if part.resource is not None:
        return f'Resource: {part.resource.uri}'
    if part.media is None:
        value = part.data if part.data is not None else part.model_dump(mode='json', by_alias=True, exclude_none=True)
        return json.dumps(value, ensure_ascii=False)
    url = part.media.url
    data_type = _base64_data_type(url)
    content_type = _media_type(part.media)
    if content_type.startswith('text/') and data_type:
        try:
            return base64.b64decode(url.partition(',')[2]).decode('utf-8', errors='replace')
        except binascii.Error:
            pass
    elif not content_type or content_type.startswith('image/') or (data_type and content_type == 'application/pdf'):
        return _user_media(part.media)
    return f'[{content_type or "media"} content omitted: not supported by the model]'


def _tool_output(part: Part) -> tuple[Item, list[dict[str, Any]]]:
    """A tool response's ``function_call_output`` item, and the input content for the media it returned.

    The output takes only text, so the response's text content joins it. Its media goes in a user item after the
    outputs, headed by the tool's name, and the output notes that it follows.
    """
    response = part.tool_response
    assert response is not None
    texts: list[str] = []
    if isinstance(response.output, str):
        texts.append(response.output)
    elif response.output is not None:
        texts.append(json.dumps(response.output, ensure_ascii=False))
    media: list[dict[str, Any]] = []
    for content_part in response.content or []:
        converted = _tool_content(Part.model_validate(content_part))
        if isinstance(converted, str):
            texts.append(converted)
        else:
            media.append(converted)
    if media:
        texts.append(f'[{len(media)} media part(s) follow in the next message]')
        media.insert(0, {'type': 'input_text', 'text': f'Media returned by tool "{response.name}":'})
    return {'type': 'function_call_output', 'call_id': response.ref or '', 'output': '\n\n'.join(texts)}, media


def _is_data(part: Part) -> bool:
    """Whether ``part`` is a data part; a ``data: None`` beside another kind doesn't count."""
    if part.data is not None:
        return True
    return 'data' in part.model_fields_set and all(
        value is None
        for value in (
            part.text,
            part.media,
            part.tool_request,
            part.tool_response,
            part.reasoning,
            part.custom,
            part.resource,
        )
    )


def _media_type(media: Media) -> str:
    """The part's content type, else a ``data:`` URL's header, else the type a URL's file extension names."""
    url = media.url
    if media.content_type:
        content_type = media.content_type
    elif url.startswith('data:'):
        content_type = parse_data_uri_content_type(url)
    else:
        content_type = mimetypes.guess_type(urlsplit(url).path)[0] or ''
    return content_type.split(';', 1)[0].strip().lower()


def _user_media(media: Media) -> dict[str, Any]:
    url = media.url
    content_type = _media_type(media)
    if not content_type or content_type.startswith('image/'):
        return {'type': 'input_image', 'image_url': url}
    if content_type.startswith(('audio/', 'video/')):
        raise GenkitError(status='INVALID_ARGUMENT', message=f'The Responses API does not take {content_type} input.')
    if url.startswith('data:'):
        return {
            'type': 'input_file',
            'filename': f'file{mimetypes.guess_extension(content_type) or ""}',
            'file_data': url,
        }
    return {'type': 'input_file', 'file_url': url}


def _user_items(message: Message) -> list[Item]:
    items: list[Item] = []
    content: list[dict[str, Any]] = []
    tool_media: list[dict[str, Any]] = []

    def flush() -> None:
        if content:
            items.append({'role': 'user', 'content': list(content)})
            content.clear()

    for part in message.content:
        if part.text is not None:
            content.append({'type': 'input_text', 'text': part.text})
        elif part.media is not None:
            content.append(_user_media(part.media))
        elif part.tool_response is not None:
            flush()
            output, media = _tool_output(part)
            items.append(output)
            tool_media.extend(media)
        elif _is_data(part):
            content.append({'type': 'input_text', 'text': json.dumps(part.data, ensure_ascii=False)})
    flush()
    if tool_media:
        items.append({'role': 'user', 'content': tool_media})
    return items


def _same_item(item: Item, env: Item) -> bool:
    item_id = item.get('id')
    return bool(item_id) and item_id == env.get('id') and item.get('type') == env.get('type')


_BASE64_DATA_URL: Final = re.compile(r'data:[^;]+;base64,(.+)')


def _base64_of(url: str) -> str | None:
    """The base64 data of a data URL, or None when ``url`` is not one."""
    match = _BASE64_DATA_URL.fullmatch(url)
    return match.group(1) if match else None


def _input_only(env: Item) -> bool:
    if env['type'] not in _INPUT_ONLY_ITEM_TYPES:
        return False
    logger.warning(
        'Not sending an item from a model message back to OpenAI: it is an input item, not model output',
        item_type=env['type'],
    )
    return True


def _caller_action(env: Item) -> bool:
    if env['type'] not in CALLER_ACTION_ITEM_TYPES:
        return False
    logger.warning(
        'Not sending an item from a model message back to OpenAI: the plugin cannot handle it',
        item_type=env['type'],
    )
    return True


def _foreign_role(env: Item) -> bool:
    role = env.get('role')
    if env['type'] == 'message' or role is None or role == 'assistant':
        return False
    logger.warning(
        'Not sending an item from a model message back to OpenAI: its role is not assistant',
        item_type=env['type'],
        role=role,
    )
    return True


def _model_items(message: Message, *, stateless: bool) -> list[Item]:
    items: list[Item] = []
    tool_media: list[dict[str, Any]] = []
    stored = _openai_metadata(message).get('stored') is True
    # The item the previous part added to, while the next part may still join it.
    open_item: Item | None = None

    for part in message.content:
        env = envelope(part)
        if env is not None and _foreign_role(env):
            open_item = None
            continue
        if part.tool_response is not None:
            output, media = _tool_output(part)
            items.append(output)
            tool_media.extend(media)
            open_item = None
        elif part.reasoning is not None:
            if env is None or env['type'] != 'reasoning':
                open_item = None
                continue
            if open_item is None or not _same_item(open_item, env):
                open_item = {**_without(env, 'summary'), 'summary': []}
                items.append(open_item)
            if part.reasoning:
                own = cast(list[dict[str, Any]], env.get('summary') or [{'type': 'summary_text'}])
                open_item['summary'].append({**copy.deepcopy(own[0]), 'text': part.reasoning})
        elif (part.text is not None or part.custom is not None) and env is not None and env['type'] == 'message':
            if open_item is None or not _same_item(open_item, env):
                open_item = {**_without(env, 'content'), 'role': 'assistant', 'content': []}
                items.append(open_item)
            own_entries = cast(list[dict[str, Any]], env.get('content') or [{'type': 'output_text'}])
            entry = copy.deepcopy(own_entries[0])
            if part.text is not None:
                entry['type'] = 'output_text'
                entry['text'] = part.text
                entry['annotations'] = copy.deepcopy(_openai_metadata(part).get('annotations') or [])
            open_item['content'].append(entry)
        elif part.text is not None or _is_data(part):
            text = part.text if part.text is not None else json.dumps(part.data, ensure_ascii=False)
            if open_item is None or 'id' in open_item or open_item.get('type') != 'message':
                open_item = {'type': 'message', 'role': 'assistant', 'content': []}
                items.append(open_item)
            open_item['content'].append({'type': 'output_text', 'text': text, 'annotations': []})
        elif part.tool_request is not None:
            request = part.tool_request
            base = _without(env, 'name', 'arguments') if env is not None and env['type'] == 'function_call' else {}
            items.append({
                **base,
                'type': 'function_call',
                'call_id': request.ref or base.get('call_id') or '',
                'name': request.name,
                'arguments': '{}' if request.input is None else json.dumps(request.input, ensure_ascii=False),
            })
            open_item = None
        elif part.media is not None:
            image_id = env.get('id') if env is not None and env['type'] == 'image_generation_call' else None
            if env is None or not isinstance(image_id, str) or not image_id:
                logger.warning(
                    'Not sending media from a model message back to OpenAI: '
                    'the Responses API takes only text in assistant input.'
                )
            elif stored:
                items.append({**_without(env, 'result'), 'result': _base64_of(part.media.url)})
            else:
                logger.warning(
                    'Not replaying a generated image from an unstored response; the API cannot find it',
                    item_id=image_id,
                )
            open_item = None
        elif part.custom is not None and env is not None:
            if env['type'] == 'image_generation_call':
                logger.warning('Not replaying an image call that produced no image', item_id=env.get('id'))
            elif env['type'] != 'function_call' and not _input_only(env) and not _caller_action(env):
                items.append(copy.deepcopy(env))
            open_item = None
        else:
            open_item = None

    if stateless and any(i.get('type') == 'reasoning' and not i.get('encrypted_content') for i in items):
        # A reasoning item from a stored response has no encrypted_content to stand in for it, and the ids of
        # its turn point at server state this request does not use.
        # A stored image is the exception: the API finds it only by its id.
        items = [
            i if i.get('type') == 'image_generation_call' else _without(i, 'id')
            for i in items
            if i.get('type') != 'reasoning' or i.get('encrypted_content')
        ]
    if tool_media:
        items.append({'role': 'user', 'content': tool_media})
    return items


def input_from_messages(
    messages: list[Message], *, stateless: bool, chained_after: int = -1
) -> tuple[str | None, list[Item]]:
    """The ``instructions`` and ``input`` items for ``messages``.

    The leading system messages become ``instructions``; a later one becomes a
    ``developer`` item.

    Args:
        messages: The conversation, with any wrapped tool inputs already wrapped.
        stateless: The request has ``store: false``, so stored items can't be referenced by id.
        chained_after: Index of the message the request chains on. Messages up
            to it are not sent, except the leading system messages: the server
            does not keep ``instructions``.

    Raises:
        GenkitError: INVALID_ARGUMENT for content the Responses API can't take in that role.
    """
    instructions: list[str] = []
    items: list[Item] = []
    leading = next((i for i, m in enumerate(messages) if m.role != Role.SYSTEM), len(messages))
    for index, message in enumerate(messages):
        if leading <= index <= chained_after:
            continue
        if message.role == Role.SYSTEM:
            text = _text_of(message, 'system')
            if index < leading:
                instructions.append(text)
            else:
                items.append({'role': 'developer', 'content': text})
            continue
        if message.role == Role.MODEL:
            items.extend(_model_items(message, stateless=stateless))
        elif message.role in (Role.USER, Role.TOOL):
            items.extend(_user_items(message))
        else:
            raise GenkitError(status='INVALID_ARGUMENT', message=f'Unknown message role {message.role!r}.')
    return ('\n\n'.join(instructions) if instructions else None), _without_repeated_ids(items)


def _without_repeated_ids(items: list[Item]) -> list[Item]:
    """``items`` with the id stripped from any item whose id an earlier item already sent.

    A repeated image is dropped instead: the API needs its id and rejects the duplicate.
    """
    seen: set[str] = set()
    result: list[Item] = []
    for item in items:
        item_id = item.get('id')
        if isinstance(item_id, str) and item_id in seen:
            if item.get('type') == 'image_generation_call':
                logger.warning(
                    'Not replaying a generated image a second time; the API rejects a repeated id', item_id=item_id
                )
                continue
            item = _without(item, 'id')
        elif isinstance(item_id, str):
            seen.add(item_id)
        result.append(item)
    return result
