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

"""Responses API items to Genkit parts and back."""

import json
import mimetypes
from typing import Any, Final, TypeAlias, cast
from urllib.parse import urlsplit

from genkit_openai._models._utils import parse_data_uri_content_type

from genkit import GenkitError, Media, Message, Part, Role

Item: TypeAlias = dict[str, Any]

OPENAI_METADATA_KEY: Final = 'openai'


def _message_parts(item: Item, refusals: list[str]) -> list[Part]:
    parts: list[Part] = []
    for entry in item.get('content') or []:
        entry = cast(dict[str, Any], entry)
        if entry.get('type') == 'output_text':
            parts.append(Part(text=entry.get('text') or ''))
        elif entry.get('type') == 'refusal':
            refusals.append(entry.get('refusal') or '')
    return parts


def _reasoning_parts(item: Item) -> list[Part]:
    summary = cast(list[dict[str, Any]], item.get('summary') or [])
    return [Part(reasoning=entry.get('text') or '') for entry in summary]


def parts_from_output(output: list[Item]) -> tuple[list[Part], str | None]:
    """Genkit parts for a response's ``output`` items, in order, and the refusal text if the model refused.

    Raises:
        GenkitError: UNIMPLEMENTED for an item other than a message or reasoning.
    """
    parts: list[Part] = []
    refusals: list[str] = []
    for item in output:
        item_type = item.get('type')
        if item_type == 'message':
            parts.extend(_message_parts(item, refusals))
        elif item_type == 'reasoning':
            parts.extend(_reasoning_parts(item))
        else:
            raise GenkitError(
                status='UNIMPLEMENTED',
                message=f'The model returned a {item_type} item, which the Genkit OpenAI plugin cannot handle yet.',
            )
    return parts, ''.join(refusals) if refusals else None


def _text_of(message: Message, role: str) -> str:
    texts: list[str] = []
    for part in message.content:
        if part.text is None:
            raise GenkitError(
                status='INVALID_ARGUMENT', message=f'A {role} message on the Responses API takes only text.'
            )
        texts.append(part.text)
    return ''.join(texts)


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

    def flush() -> None:
        if content:
            items.append({'role': 'user', 'content': list(content)})
            content.clear()

    for part in message.content:
        if part.text is not None:
            content.append({'type': 'input_text', 'text': part.text})
        elif part.media is not None:
            content.append(_user_media(part.media))
        elif _is_data(part):
            content.append({'type': 'input_text', 'text': json.dumps(part.data, ensure_ascii=False)})
    flush()
    return items


def _model_items(message: Message) -> list[Item]:
    items: list[Item] = []
    # The item the previous part added to, while the next part may still join it.
    open_item: Item | None = None

    for part in message.content:
        if part.text is not None or _is_data(part):
            text = part.text if part.text is not None else json.dumps(part.data, ensure_ascii=False)
            if open_item is None:
                open_item = {'type': 'message', 'role': 'assistant', 'content': []}
                items.append(open_item)
            open_item['content'].append({'type': 'output_text', 'text': text, 'annotations': []})
        elif part.media is not None:
            raise GenkitError(
                status='INVALID_ARGUMENT',
                message='An assistant message on the Responses API cannot hold media.',
            )
        else:
            open_item = None
    return items


def input_from_messages(messages: list[Message]) -> tuple[str | None, list[Item]]:
    """The ``instructions`` and ``input`` items for ``messages``.

    The leading system messages become ``instructions``; a later one becomes a
    ``developer`` item.

    Args:
        messages: The conversation.

    Raises:
        GenkitError: INVALID_ARGUMENT for content the Responses API can't take in that role.
    """
    instructions: list[str] = []
    items: list[Item] = []
    leading = True
    for message in messages:
        if message.role == Role.SYSTEM:
            text = _text_of(message, 'system')
            if leading:
                instructions.append(text)
            else:
                items.append({'role': 'developer', 'content': text})
            continue
        leading = False
        if message.role == Role.MODEL:
            items.extend(_model_items(message))
        elif message.role in (Role.USER, Role.TOOL):
            items.extend(_user_items(message))
        else:
            raise GenkitError(status='INVALID_ARGUMENT', message=f'Unknown message role {message.role!r}.')
    return ('\n\n'.join(instructions) if instructions else None), items
