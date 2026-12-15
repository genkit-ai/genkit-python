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

"""Helpers for mapping multipart ToolResponse.content to Gemini wire payloads.

Deliver every part Gemini accepts natively and degrade everything else (plain
text files, resources, unsupported or malformed media) to text notes rather
than failing the request or dropping parts silently.
"""

from __future__ import annotations

import base64
import binascii
import json
import mimetypes
from urllib.parse import unquote_to_bytes, urlsplit

from pydantic import ValidationError

from genkit import Media, Part

_GEMINI_DOCUMENT_MIME_TYPES: frozenset[str] = frozenset({
    'application/pdf',
    'text/csv',
    'application/msword',
    'application/vnd.ms-excel',
    'application/vnd.ms-powerpoint',
})

_GEMINI_DOCUMENT_MIME_PREFIXES: tuple[str, ...] = (
    'application/vnd.openxmlformats-officedocument.',
    'application/vnd.oasis.opendocument.',
)


def normalize_tool_content_item(item: object) -> Part | str:
    """Normalize a ToolResponse.content item into a Part, or JSON text on failure.

    At runtime ``_generate.py`` populates ``ToolResponse.content`` with camelCase
    wire dicts (via ``parts_to_wire``), while callers and tests often pass
    ``Part`` instances directly. Invalid items degrade to JSON text instead of
    raising.
    """
    if isinstance(item, Part):
        return item
    try:
        return Part.model_validate(item)
    except ValidationError:
        return json.dumps(item, default=str)


def is_data_url(url: str) -> bool:
    """True when ``url`` uses the ``data:`` scheme (case-insensitive per RFC 3986)."""
    return url[:5].lower() == 'data:'


def normalize_mime_type(mime_type: str | None) -> str:
    """Strip parameters (``;charset=...``) and lowercase a MIME type."""
    if not mime_type:
        return ''
    return mime_type.split(';', 1)[0].strip().lower()


def _parse_data_url_header(header: str) -> tuple[str, str | None, bool]:
    """Parse a ``data:`` URL header into ``(mime_type, charset, is_base64)``."""
    segments = [seg.strip() for seg in header.split(';')]
    if segments and '=' not in segments[0]:
        mime_type = segments[0].lower()
        params = segments[1:]
    else:
        mime_type = ''
        params = segments
    is_base64 = False
    charset: str | None = None
    for seg in params:
        lower = seg.lower()
        if lower == 'base64':
            is_base64 = True
        elif lower.startswith('charset='):
            value = seg.split('=', 1)[1].strip().strip('"\'')
            if value:
                charset = value
    return mime_type, charset, is_base64


def parse_data_url(url: str) -> tuple[str, bytes] | None:
    """Parse an inline ``data:`` URL into ``(mime_type, raw_bytes)``.

    Handles both ``;base64,`` payloads (including multi-parameter headers such
    as ``data:text/plain;charset=utf-8;base64,...``) and percent-encoded
    non-base64 payloads (``data:text/plain,hello%20world``). Returns ``None``
    for malformed URLs or invalid base64 payloads without raising.
    """
    if not is_data_url(url) or ',' not in url:
        return None
    header, payload = url[5:].split(',', 1)
    mime_type, _, is_base64 = _parse_data_url_header(header)
    if is_base64:
        cleaned = ''.join(payload.split())
        try:
            raw = base64.b64decode(cleaned, validate=True)
        except (binascii.Error, ValueError):
            return None
        return mime_type, raw
    return mime_type, unquote_to_bytes(payload)


def decode_data_url_text(url: str) -> str | None:
    """Decode an inline ``data:`` URL as text (using its charset or UTF-8), or ``None`` if malformed."""
    parsed = parse_data_url(url)
    if parsed is None:
        return None
    _, raw = parsed
    header = url[5:].split(',', 1)[0]
    _, charset, _ = _parse_data_url_header(header)
    encoding = charset or 'utf-8'
    try:
        return raw.decode(encoding, errors='replace')
    except (LookupError, UnicodeError):
        return raw.decode('utf-8', errors='replace')


def media_mime_type(media: Media) -> str:
    """Return the normalized MIME type of a media part from content_type or URL."""
    if media.content_type:
        normalized = normalize_mime_type(media.content_type)
        if normalized:
            return normalized
    url = media.url
    if is_data_url(url):
        if ',' not in url:
            return ''
        header = url[5:].split(',', 1)[0]
        mime_type, _, is_base64 = _parse_data_url_header(header)
        if not mime_type and not is_base64:
            return 'text/plain'
        return mime_type
    try:
        path = urlsplit(url).path
    except ValueError:
        return ''
    guessed, _ = mimetypes.guess_type(path)
    return guessed.lower() if guessed else ''


def is_inline_text_media(mime_type: str, url: str) -> bool:
    """True for inline ``data:`` URLs of ``text/*`` types other than CSV."""
    return mime_type.startswith('text/') and mime_type != 'text/csv' and is_data_url(url)


def is_gemini_document_mime_type(mime_type: str) -> bool:
    """Document MIME types Gemini accepts in function results."""
    return mime_type in _GEMINI_DOCUMENT_MIME_TYPES or mime_type.startswith(_GEMINI_DOCUMENT_MIME_PREFIXES)


def is_gemini_tool_result_mime_type(mime_type: str) -> bool:
    """Whether Gemini accepts a media MIME type in a function result.

    Unknown types (empty string, e.g. a remote URL without an extension) are
    passed through and left to the API.
    """
    return (
        not mime_type
        or mime_type.startswith(('image/', 'audio/', 'video/', 'text/'))
        or is_gemini_document_mime_type(mime_type)
    )


def tool_content_note(part: Part) -> str:
    """Text standing in for a tool response part Gemini can't take natively."""
    if part.resource is not None:
        return f'Resource: {part.resource.uri}'
    if part.media is not None:
        mime = media_mime_type(part.media) or 'media'
        return f'[{mime} content omitted: not supported by the model]'
    if part.data is not None:
        return json.dumps(part.data, default=str)
    return json.dumps(part.model_dump(by_alias=True, exclude_none=True), default=str)
