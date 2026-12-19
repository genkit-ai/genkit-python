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

"""Anthropic plugin utility functions.

Pure-function helpers for converting Genkit content parts to Anthropic API
format. Extracted from the model module for independent unit testing.

See:
    - Cache control: https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching
    - Document input: https://docs.anthropic.com/en/docs/build-with-claude/pdf-support
"""

import base64
import binascii
import json
import mimetypes
import re
import urllib.parse
from typing import Any, NamedTuple

from pydantic import ValidationError

from genkit import Part, get_logger
from genkit.model import GenerationUsage, ModelRequest, ToolResponse

logger = get_logger(__name__)

# Image MIME types supported by Anthropic's Base64ImageSourceParam.
ANTHROPIC_IMAGE_MIME_TYPES = frozenset({
    'image/jpeg',
    'image/png',
    'image/gif',
    'image/webp',
})

# PDF MIME type for document handling.
PDF_MIME_TYPE = 'application/pdf'

# Plain text MIME type for document handling.
TEXT_MIME_TYPE = 'text/plain'

# MIME types supported by Anthropic's DocumentBlockParam.
DOCUMENT_MIME_TYPES = frozenset({PDF_MIME_TYPE, TEXT_MIME_TYPE})

__all__ = [
    'ANTHROPIC_IMAGE_MIME_TYPES',
    'DOCUMENT_MIME_TYPES',
    'PDF_MIME_TYPE',
    'TEXT_MIME_TYPE',
    'build_cache_usage',
    'get_cache_control',
    'get_redacted_thinking_data',
    'get_thinking_signature',
    'is_tool_response_error',
    'maybe_strip_fences',
    'strip_markdown_fences',
    'to_anthropic_document',
    'to_anthropic_image',
    'to_anthropic_media',
    'to_anthropic_tool_result_content',
    'to_anthropic_tool_result_part',
]


def strip_markdown_fences(text: str) -> str:
    r"""Strip markdown code fences from a JSON response.

    Models sometimes wrap JSON output in markdown fences like
    ``\`\`\`json ... \`\`\``` even when instructed to output raw
    JSON.  This helper removes the fences.

    Args:
        text: The response text, possibly wrapped in fences.

    Returns:
        The text with markdown fences removed, or the original
        text if no fences are found.
    """
    stripped = text.strip()
    match = re.match(r'^```(?:json)?\s*\n?(.*?)\n?\s*```$', stripped, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def maybe_strip_fences(request: ModelRequest, parts: list[Part]) -> list[Part]:
    """Strip markdown fences from text parts when JSON output is expected.

    Args:
        request: The original generate request.
        parts: The response content parts.

    Returns:
        Parts with fences stripped from text if JSON was requested.
    """
    if request.output_format != 'json':
        return parts

    cleaned: list[Part] = []
    changed = False
    for part in parts:
        if part.text is not None and part.text:
            cleaned_text = strip_markdown_fences(part.text)
            if cleaned_text != part.text:
                cleaned.append(Part.from_text(cleaned_text))
                changed = True
            else:
                cleaned.append(part)
        else:
            cleaned.append(part)
    return cleaned if changed else parts


def get_cache_control(part: Part) -> dict[str, str] | None:
    """Extract cache_control metadata from a content part.

    Genkit parts can carry arbitrary metadata. If a part has
    ``metadata.cache_control``, it is passed through to the
    Anthropic API as cache control configuration.

    Supported format::

        Part.from_text('...', metadata={'cache_control': {'type': 'ephemeral'}})

    Args:
        part: A message content part.

    Returns:
        Cache control dict (e.g. ``{'type': 'ephemeral'}``) or None.
    """
    metadata = part.metadata
    if not isinstance(metadata, dict):
        return None

    cache_ctrl = metadata.get('cache_control')
    if cache_ctrl and isinstance(cache_ctrl, dict):
        return cache_ctrl
    return None


def get_redacted_thinking_data(part: Part) -> str | None:
    """Extract redacted thinking data from a part's custom field."""
    custom = part.custom
    if not isinstance(custom, dict):
        return None
    redacted = custom.get('redactedThinking')
    return redacted if isinstance(redacted, str) else None


def get_thinking_signature(part: Part) -> str | None:
    """Extract the Anthropic thinking signature from ``metadata.thoughtSignature``.

    ``thoughtSignature`` is the key every plugin writes, so it is the only one
    read. Go stores ``signature`` as bytes, so a chat saved by Go holds base64
    of the signature rather than the signature, and Claude rejects it.
    """
    metadata = part.metadata
    if not isinstance(metadata, dict):
        return None

    signature = metadata.get('thoughtSignature')
    return signature if isinstance(signature, str) else None


def to_anthropic_document(url: str, content_type: str) -> dict[str, Any]:
    """Convert a media URL to Anthropic DocumentBlockParam.

    Supports base64-encoded and URL-based document sources for
    ``application/pdf`` and ``text/plain`` types.

    See: https://docs.anthropic.com/en/docs/build-with-claude/pdf-support

    Args:
        url: The document URL or data URI.
        content_type: The MIME type of the document.

    Returns:
        Anthropic document block dict.
    """
    if url.startswith('data:'):
        _, base64_data = url.split(',', 1)
        return {
            'type': 'document',
            'source': {
                'type': 'base64',
                'media_type': content_type,
                'data': base64_data,
            },
        }

    # URL-based document source — only PDF supports URL source.
    if content_type == PDF_MIME_TYPE:
        return {
            'type': 'document',
            'source': {'type': 'url', 'url': url},
        }

    # Plain text from URL: fall back to text block since Anthropic's
    # URL source only supports PDFs.
    logger.warning(
        'Plain text URL documents are not supported by Anthropic DocumentBlockParam; falling back to text block.'
    )
    return {'type': 'text', 'text': f'[Document: {url}]'}


def to_anthropic_image(url: str, content_type: str) -> dict[str, Any]:
    """Convert to Anthropic image block.

    Args:
        url: The image URL or data URI.
        content_type: The MIME type of the image.

    Returns:
        Anthropic image block dict.
    """
    if url.startswith('data:'):
        _, base64_data = url.split(',', 1)
        img_content_type = content_type or url.split(':')[1].split(';')[0]
        return {
            'type': 'image',
            'source': {
                'type': 'base64',
                'media_type': img_content_type,
                'data': base64_data,
            },
        }
    return {'type': 'image', 'source': {'type': 'url', 'url': url}}


def to_anthropic_media(media_part: Part) -> dict[str, Any]:
    """Convert a media part to the appropriate Anthropic format.

    Routes to ``document`` block for PDF/plain-text MIME types,
    and ``image`` block for image MIME types.

    Args:
        media_part: A part with media.

    Returns:
        Anthropic content block dict (document or image).
    """
    media = media_part.media
    if media is None:
        raise ValueError('expected a media part')
    url = media.url
    content_type = media.content_type or ''

    # Infer MIME type from data URI if not explicitly set.
    if not content_type and url.startswith('data:'):
        content_type = url.split(':')[1].split(';')[0]

    # Route PDFs and plain text to DocumentBlockParam.
    if content_type in DOCUMENT_MIME_TYPES:
        return to_anthropic_document(url, content_type)

    # Default: image handling.
    return to_anthropic_image(url, content_type)


class _ParsedDataUrl(NamedTuple):
    """Parsed components of an RFC 2397 ``data:`` URL."""

    media_type: str
    charset: str
    is_base64: bool
    payload: str


def _parse_data_url(url: str) -> _ParsedDataUrl | None:
    """Parse an RFC 2397 ``data:`` URL without raising on malformed inputs."""
    if url[:5].lower() != 'data:' or ',' not in url:
        return None
    header, payload = url[5:].split(',', 1)
    raw_tokens = [token.strip() for token in header.split(';')]
    is_base64 = len(raw_tokens) > 1 and raw_tokens[-1].lower() == 'base64'
    param_tokens = raw_tokens[:-1] if is_base64 else raw_tokens

    media_type = ''
    charset = 'utf-8'
    if param_tokens:
        first = param_tokens[0]
        if first and '=' not in first:
            media_type = first.lower()
            param_list = param_tokens[1:]
        else:
            param_list = param_tokens
        for param in param_list:
            key, sep, value = param.partition('=')
            if sep and key.strip().lower() == 'charset' and value.strip():
                charset = value.strip()

    return _ParsedDataUrl(
        media_type=media_type,
        charset=charset,
        is_base64=is_base64,
        payload=payload,
    )


def _validate_base64(payload: str) -> str | None:
    """Return whitespace-stripped base64 data if valid and non-empty, else None."""
    cleaned = ''.join(payload.split())
    if not cleaned:
        return None
    try:
        base64.b64decode(cleaned, validate=True)
    except (ValueError, binascii.Error):
        return None
    return cleaned


def _decode_text_data_url(parsed: _ParsedDataUrl) -> str | None:
    """Decode a ``text/*`` data URL (base64 or percent-encoded), or None if malformed."""
    if parsed.is_base64:
        cleaned = ''.join(parsed.payload.split())
        try:
            raw_bytes = base64.b64decode(cleaned, validate=True)
        except (ValueError, binascii.Error):
            return None
        try:
            return raw_bytes.decode(parsed.charset, errors='replace')
        except LookupError:
            return raw_bytes.decode('utf-8', errors='replace')

    try:
        return urllib.parse.unquote(parsed.payload, encoding=parsed.charset, errors='replace')
    except LookupError:
        return urllib.parse.unquote(parsed.payload, encoding='utf-8', errors='replace')


def _is_http_url(url: str) -> bool:
    """Return True if ``url`` uses an HTTP or HTTPS scheme."""
    lower = url.lower()
    return lower.startswith('http://') or lower.startswith('https://')


def _omitted_media_block(mime_type: str) -> dict[str, Any]:
    """Build a text fallback block for unsupported or malformed media."""
    label = mime_type or 'media'
    return {'type': 'text', 'text': f'[{label} content omitted: not supported by the model]'}


def _serialize_tool_value(value: object) -> str:
    """Serialize a tool output or fallback value to text.

    Plain strings are preserved as-is; structured values are JSON-serialized so
    the model receives valid JSON rather than Python ``repr()`` syntax.
    """
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return str(value)


def is_tool_response_error(part: Part) -> bool:
    """Return True if ``part.metadata`` marks the tool response as an error."""
    metadata = part.metadata
    if not isinstance(metadata, dict):
        return False
    return bool(metadata.get('isError') or metadata.get('is_error'))


def to_anthropic_tool_result_part(item: object) -> dict[str, Any]:
    """Convert one ``ToolResponse.content`` item to an Anthropic tool_result content block.

    Accepts both :class:`Part` instances and camelCase wire dicts produced by
    ``parts_to_wire()``. Malformed or unsupported media degrades to a text note
    rather than raising.
    """
    if isinstance(item, Part):
        part = item
    else:
        try:
            part = Part.model_validate(item)
        except ValidationError:
            return {'type': 'text', 'text': _serialize_tool_value(item)}

    if part.text is not None:
        return {'type': 'text', 'text': part.text}

    if part.media is not None:
        url = part.media.url
        explicit_mime = (part.media.content_type or '').split(';', 1)[0].strip().lower()

        if url[:5].lower() == 'data:':
            parsed = _parse_data_url(url)
            if parsed is None:
                return _omitted_media_block(explicit_mime)
            mime = explicit_mime or parsed.media_type
            if not mime and not parsed.is_base64:
                mime = TEXT_MIME_TYPE

            if mime in ANTHROPIC_IMAGE_MIME_TYPES:
                if parsed.is_base64:
                    b64_data = _validate_base64(parsed.payload)
                    if b64_data is not None:
                        return {
                            'type': 'image',
                            'source': {
                                'type': 'base64',
                                'media_type': mime,
                                'data': b64_data,
                            },
                        }
                return _omitted_media_block(mime)

            if mime == PDF_MIME_TYPE:
                if parsed.is_base64:
                    b64_data = _validate_base64(parsed.payload)
                    if b64_data is not None:
                        return {
                            'type': 'document',
                            'source': {
                                'type': 'base64',
                                'media_type': PDF_MIME_TYPE,
                                'data': b64_data,
                            },
                        }
                return _omitted_media_block(mime)

            if mime.startswith('text/'):
                decoded = _decode_text_data_url(parsed)
                if decoded is not None:
                    return {'type': 'text', 'text': decoded}
                return _omitted_media_block(mime)

            return _omitted_media_block(mime)

        if _is_http_url(url):
            mime = explicit_mime
            if not mime:
                try:
                    path = urllib.parse.urlsplit(url).path
                except ValueError:
                    return _omitted_media_block('')
                guessed, encoding = mimetypes.guess_type(path, strict=False)
                if encoding:
                    return _omitted_media_block(f'application/{encoding}')
                mime = guessed.lower() if guessed else ''
            if mime == PDF_MIME_TYPE:
                return {'type': 'document', 'source': {'type': 'url', 'url': url}}
            if mime in ANTHROPIC_IMAGE_MIME_TYPES or not mime:
                return {'type': 'image', 'source': {'type': 'url', 'url': url}}
            return _omitted_media_block(mime)

        return _omitted_media_block(explicit_mime)

    if part.resource is not None:
        return {'type': 'text', 'text': f'Resource: {part.resource.uri}'}

    if part.data is not None:
        return {'type': 'text', 'text': _serialize_tool_value(part.data)}

    if part.custom is not None:
        return {'type': 'text', 'text': _serialize_tool_value(part.custom)}

    return {'type': 'text', 'text': _serialize_tool_value(part.model_dump(exclude_none=True, by_alias=True))}


def to_anthropic_tool_result_content(tool_response: ToolResponse) -> str | list[dict[str, Any]]:
    """Build the ``content`` payload for an Anthropic ``tool_result`` block."""
    blocks: list[dict[str, Any]] = []
    if tool_response.output is not None:
        text = _serialize_tool_value(tool_response.output)
        if text:
            blocks.append({'type': 'text', 'text': text})
    if tool_response.content:
        for item in tool_response.content:
            block = to_anthropic_tool_result_part(item)
            if block['type'] == 'text' and not block['text']:
                continue
            blocks.append(block)
    if not blocks:
        return ''
    return blocks


def build_cache_usage(
    input_tokens: int,
    output_tokens: int,
    basic_usage: GenerationUsage,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
) -> GenerationUsage:
    """Build GenerationUsage with cache-aware token counts.

    Anthropic's ``input_tokens`` leaves out tokens read from and written to the
    prompt cache, so both are added back to make ``input_tokens`` the full
    prompt (matching Gemini, OpenAI, Go, and OpenTelemetry GenAI), with
    ``cached_content_tokens`` and ``cache_write_tokens`` as subsets.

    Args:
        input_tokens: Uncached input token count from the API response.
        output_tokens: Output token count from the API response.
        basic_usage: Basic character/image usage from message content.
        cache_creation_input_tokens: Tokens for newly created cache entries.
        cache_read_input_tokens: Tokens read from existing cache entries.

    Returns:
        GenerationUsage with inclusive ``input_tokens`` and ``total_tokens``,
        ``cached_content_tokens`` / ``cache_write_tokens`` set when non-zero,
        and Anthropic's raw key names preserved on ``custom``.
    """
    custom: dict[str, float] = {}
    if cache_creation_input_tokens:
        custom['cache_creation_input_tokens'] = cache_creation_input_tokens
    if cache_read_input_tokens:
        custom['cache_read_input_tokens'] = cache_read_input_tokens

    total_input_tokens = input_tokens + cache_read_input_tokens + cache_creation_input_tokens

    return GenerationUsage(
        input_tokens=total_input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_input_tokens + output_tokens,
        input_characters=basic_usage.input_characters,
        output_characters=basic_usage.output_characters,
        input_images=basic_usage.input_images,
        output_images=basic_usage.output_images,
        cached_content_tokens=cache_read_input_tokens or None,
        cache_write_tokens=cache_creation_input_tokens or None,
        custom=custom if custom else None,
    )
