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


"""Utility functions for OpenAI compatible models."""

import base64
import json
import mimetypes
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, NoReturn, cast
from urllib.parse import unquote_to_bytes, urlsplit

import httpx
from openai import (
    APIConnectionError,
    APIError,
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
    BaseModel,
)
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from pydantic import ValidationError

from genkit import GenkitError, Message, Part, Role
from genkit.model import ModelRequest, ToolRequest, ToolResponse
from genkit.plugin_api import StatusName, provider_error

# The SDK wraps httpx failures in APITimeoutError / APIConnectionError only
# while sending. A connection that drops while the SSE stream is being read
# comes out of ``async for`` as a raw httpx error, so catch these too.
STREAM_TRANSPORT_ERRORS: tuple[type[Exception], ...] = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)

# Everything reraise_openai_error classifies; model calls catch exactly this.
OPENAI_CALL_ERRORS: tuple[type[Exception], ...] = (APIError, ValueError, *STREAM_TRANSPORT_ERRORS)

# Codes and types OpenAI reports in an error body. A stream that already
# returned 200 reports a later failure only this way, as an SSE chunk with
# an `error` object. The code is more specific, so it is checked first.
_ERROR_CODE_TO_STATUS: dict[str, StatusName] = {
    'rate_limit_exceeded': 'RESOURCE_EXHAUSTED',
    'insufficient_quota': 'RESOURCE_EXHAUSTED',
    'context_length_exceeded': 'INVALID_ARGUMENT',
    'server_error': 'INTERNAL',
}
_ERROR_TYPE_TO_STATUS: dict[str, StatusName] = {
    'invalid_request_error': 'INVALID_ARGUMENT',
    'insufficient_quota': 'RESOURCE_EXHAUSTED',
    'server_error': 'INTERNAL',
}


def _in_band_error_status(error: APIError) -> StatusName | None:
    """Status for an error body's code or type, or None if the plugin does not know it."""
    code = error.code
    if isinstance(code, str) and code in _ERROR_CODE_TO_STATUS:
        return _ERROR_CODE_TO_STATUS[code]
    error_type = getattr(error, 'type', None)
    if isinstance(error_type, str):
        return _ERROR_TYPE_TO_STATUS.get(error_type)
    return None


def reraise_openai_error(error: Exception) -> NoReturn:
    """Re-raise an OpenAI HTTP or request-shaping error as a classified GenkitError.

    A bad request (missing text, wrong config type) is INVALID_ARGUMENT so
    retry does not burn attempts on it. A model reply we could not read
    (malformed tool JSON, empty content) is INTERNAL so retry can try again.
    A timeout is DEADLINE_EXCEEDED and a connection failure is UNAVAILABLE,
    so retry and fallback treat a flaky network like a busy provider; that
    includes a raw httpx error from a stream that dropped mid-read. An error
    reported inside a stream is classified by its code or type; one the
    plugin does not know is UNKNOWN.
    """
    if isinstance(error, APIStatusError):
        raise provider_error(error, http_status=error.status_code, headers=error.response.headers) from error
    if isinstance(error, APITimeoutError):
        raise provider_error(error, status='DEADLINE_EXCEEDED') from error
    if isinstance(error, APIConnectionError):
        raise provider_error(error, status='UNAVAILABLE') from error
    if isinstance(error, APIResponseValidationError):
        raise provider_error(error, status='INTERNAL', message=error.message) from error
    if isinstance(error, APIError):
        raise provider_error(error, status=_in_band_error_status(error) or 'UNKNOWN', message=error.message) from error
    if isinstance(error, httpx.TimeoutException):
        raise provider_error(error, status='DEADLINE_EXCEEDED') from error
    if isinstance(error, (httpx.NetworkError, httpx.RemoteProtocolError)):
        raise provider_error(error, status='UNAVAILABLE') from error
    if isinstance(error, json.JSONDecodeError):
        raise GenkitError(status='INTERNAL', message=str(error), cause=error) from error
    if isinstance(error, ValueError):
        if str(error) == 'Unable to determine content part':
            raise GenkitError(status='INTERNAL', message=str(error), cause=error) from error
        raise GenkitError(status='INVALID_ARGUMENT', message=str(error), cause=error) from error
    raise error


def _base_id(name: str) -> str:
    """The base model of a fine-tune id ``ft:<base>:<org>:<suffix>:<id>``, or the id unchanged."""
    return name.split(':')[1] if name.startswith('ft:') else name


_FORMAT_NAME_SEPARATORS = re.compile(r'[^A-Za-z0-9_-]+')
_FORMAT_NAME_MAX_LENGTH = 64


def schema_format_name(schema: Mapping[str, Any]) -> str:
    """The schema's ``title`` as a ``json_schema`` response format name.

    OpenAI only accepts names of letters, digits, ``_`` and ``-``, at most 64
    characters long. A run of any other character between allowed ones becomes
    a single ``_`` and one at either end is dropped, so ``Page[Dish]`` goes out
    as ``Page_Dish``. A title that has none of the allowed characters, or no
    title at all, gives ``Response``.
    """
    title = schema.get('title')
    if not isinstance(title, str):
        return 'Response'
    words = (word for word in _FORMAT_NAME_SEPARATORS.split(title) if word)
    return '_'.join(words)[:_FORMAT_NAME_MAX_LENGTH] or 'Response'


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


def _find_text(request: ModelRequest) -> str | None:
    """Find the first text content from the first message, if any.

    Args:
        request: The generate request.

    Returns:
        The text content, or None if no text is found.
    """
    if not request.messages:
        return None

    return next(
        (part.text for part in request.messages[0].content if part.text is not None and part.text),
        None,
    )


def _extract_text(request: ModelRequest) -> str:
    """Extract text content from the first message.

    Args:
        request: The generate request.

    Returns:
        The text content.

    Raises:
        ValueError: If no text content is found.
    """
    text = _find_text(request)
    if text is not None:
        return text

    if not request.messages:
        raise ValueError('No messages found in the request')
    raise ValueError('No text content found in the first message')


def parse_data_uri_content_type(url: str) -> str:
    """Extract the content type from a data URI.

    Parses the header part of a ``data:`` URI to extract the media type.
    Handles URIs with and without the ``;base64`` qualifier.

    Args:
        url: A data URI string (must start with ``data:``).

    Returns:
        The extracted content type, or an empty string if parsing fails.

    Examples:
        >>> parse_data_uri_content_type('data:audio/mpeg;base64,AAAA')
        'audio/mpeg'
        >>> parse_data_uri_content_type('data:text/plain,hello')
        'text/plain'
        >>> parse_data_uri_content_type('data:;base64,AAAA')
        ''
    """
    if url[:5].lower() != 'data:':
        return ''
    try:
        header, _ = url.split(',', 1)
        media_type_part = header[len('data:') :]
        return media_type_part.split(';', 1)[0]
    except ValueError:
        return ''


def decode_data_uri_bytes(url: str) -> bytes:
    """Decode the payload of a data URI or raw base64 string to bytes.

    Supports three formats:
    - ``data:`` URIs — extracts and decodes the base64 payload after the comma
    - Raw base64 strings — decoded directly
    - Remote URLs (``http://``, ``https://``) — raises ``ValueError``

    Args:
        url: A data URI, raw base64 string, or URL.

    Returns:
        The decoded bytes.

    Raises:
        ValueError: If the URL is a remote URL or contains invalid base64.
    """
    if url.startswith('data:'):
        try:
            _, b64_data = url.split(',', 1)
            return base64.b64decode(b64_data)
        except (ValueError, TypeError) as e:
            raise ValueError('Invalid data URI format') from e

    if url.startswith(('http://', 'https://')):
        raise ValueError(f'Remote URLs are not supported; provide a base64 data URI instead: {url[:50]}...')

    try:
        return base64.b64decode(url)
    except (ValueError, TypeError) as e:
        raise ValueError('Invalid base64 data provided in media URL') from e


_CLIENT_SETTING_FIELDS = ('timeout', 'extra_headers', 'extra_query', 'extra_body')


def check_extra_body(
    extra: dict[str, Any], *, managed: tuple[str, ...], label: str, hints: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Return ``extra`` as an ``extra_body``, or raise when it names a field Genkit builds or a client setting.

    ``hints`` maps a managed field to how to set it instead, appended to the error.
    """
    for field in _CLIENT_SETTING_FIELDS:
        if field in extra:
            raise GenkitError(
                status='INVALID_ARGUMENT',
                message=(
                    f'{label}: {field!r} is a client setting, not a request field; '
                    "pass it as OpenAI(client_options={'timeout': ..., 'default_headers': ...})"
                ),
            )
    for field in managed:
        if field in extra:
            hint = f'; {hints[field]}' if hints and field in hints else ''
            raise GenkitError(
                status='INVALID_ARGUMENT',
                message=(
                    f'{label}: extra field {field!r} is built by Genkit from the request '
                    f'and cannot be set from config{hint}'
                ),
            )
    return dict(extra)


def pop_extra_body(config: dict[str, Any], *, managed: tuple[str, ...], label: str) -> dict[str, Any] | None:
    """Pop ``extra`` off a dumped config as an ``extra_body``, rejecting fields Genkit builds.

    Args:
        config: The dumped config; ``extra`` is removed from it.
        managed: Body fields this endpoint builds from the request.
        label: Names the endpoint in the error.

    Returns:
        A copy of ``extra`` to pass as ``extra_body``, or None when unset.
    """
    extra = config.pop('extra', None)
    if not extra:
        return None
    return check_extra_body(extra, managed=managed, label=label)


def reject_version(config: dict[str, Any], *, label: str) -> None:
    """Raise when the config carries ``version``; image and audio endpoints have no version pin.

    Core lets ``version`` through a config class that doesn't declare it,
    since ``ModelRef.version`` adds it, so the endpoint checks it here instead
    of sending it as a request field.
    """
    if config.pop('version', None) is not None:
        raise GenkitError(
            status='INVALID_ARGUMENT',
            message=f"{label}: version is not a setting for this model; name the model in generate(model='openai/...')",
        )


def extract_config_dict(request: ModelRequest) -> dict[str, Any]:
    """Extract the config from a ModelRequest as a mutable dictionary.

    Handles both dict configs and Pydantic model configs uniformly.

    Args:
        request: The generate request.

    Returns:
        A mutable copy of the config as a dictionary, or an empty dict.
        A key set to None is left out, the same as a dumped Pydantic config,
        so callers' ``pop(key, default)`` falls back to the plugin default.
    """
    if not request.config:
        return {}
    if isinstance(request.config, dict):
        return {key: value for key, value in request.config.items() if value is not None}
    if hasattr(request.config, 'model_dump'):
        return request.config.model_dump(exclude_none=True)
    return {}


def _unmodeled_field(source: BaseModel, name: str) -> object:
    """Read a response field the OpenAI schema does not model.

    The SDK's response models allow extra fields and collect them in
    ``model_extra``, which is where a provider's non-standard fields land.

    Args:
        source: A response object from the OpenAI SDK.
        name: The wire name of the field.

    Returns:
        The field value, or None when it is absent or arrived as null.
    """
    extras = source.model_extra
    if not isinstance(extras, dict):
        return None
    return extras.get(name)


def extract_response_metadata(response: ChatCompletion | ChatCompletionChunk) -> dict[str, Any]:
    """Collect the response metadata that is not part of the generated message.

    Accepts a chat completion or a single streamed chunk of one: both carry
    the same metadata fields.

    Args:
        response: A ``ChatCompletion`` or ``ChatCompletionChunk``.

    Returns:
        A dict of the metadata fields the response actually carries, empty
        when it carries none.
    """
    metadata: dict[str, Any] = {}
    for key, value in (
        ('systemFingerprint', response.system_fingerprint),
        ('model', response.model),
        ('id', response.id),
    ):
        if isinstance(value, str) and value:
            metadata[key] = value

    # xAI returns live-search sources in an unmodeled citations field.
    citations = _unmodeled_field(response, 'citations')
    if citations is not None:
        metadata['citations'] = citations

    # A gateway reports a mid-generation upstream failure as an error object on the choice.
    failure = _unmodeled_field(response.choices[0], 'error') if response.choices else None
    if isinstance(failure, dict):
        metadata['error'] = failure

    return metadata


def _extract_media(request: ModelRequest) -> tuple[str, str]:
    """Extract media content from the first message.

    Finds the first part with media and returns its URL and
    content type. If the content type is missing, attempts to parse it
    from a data URI.

    Args:
        request: The generate request.

    Returns:
        A tuple of (media_url, content_type).

    Raises:
        ValueError: If no media content is found.
    """
    if not request.messages:
        raise ValueError('No messages found in the request')

    part_with_media = next(
        (p for p in request.messages[0].content if p.media is not None and p.media),
        None,
    )

    if not part_with_media:
        raise ValueError('No media content found in the first message')

    # Re-assert to help type checkers narrow through the generator boundary.
    assert part_with_media.media is not None
    media = part_with_media.media
    content_type = media.content_type or ''
    url = media.url
    if not content_type and url.startswith('data:'):
        content_type = parse_data_uri_content_type(url)
    return url, content_type


# Where a reasoning part keeps the signature Mistral puts on a thinking chunk,
# under the same key the Anthropic and Google plugins use for theirs.
THOUGHT_SIGNATURE = 'thoughtSignature'

# Marks a reasoning part read from a Mistral thinking chunk, so only those go
# back to Mistral: a history can hold reasoning from other models, whose text
# and signatures Mistral can't use. Part metadata, unlike the response that
# carried it, stays with the part through a JSON round trip of the history.
REASONING_SOURCE = 'reasoningSource'
MISTRAL_SOURCE = 'mistral'


def _mistral_reasoning(text: str, signature: str | None) -> Part:
    metadata: dict[str, Any] = {REASONING_SOURCE: MISTRAL_SOURCE}
    if signature is not None:
        metadata[THOUGHT_SIGNATURE] = signature
    return Part.from_reasoning(text, metadata=metadata)


def _is_mistral_reasoning(part: Part) -> bool:
    return part.reasoning is not None and (part.metadata or {}).get(REASONING_SOURCE) == MISTRAL_SOURCE


def _signature(part: Part) -> str | None:
    value = (part.metadata or {}).get(THOUGHT_SIGNATURE)
    return value if isinstance(value, str) and value else None


def reply_content(content: object) -> list[Part | str]:
    """The reasoning and the text in a reply's ``content``, in the order they came.

    OpenAI sends ``content`` as a string. Mistral sends a list of chunks
    instead when it reasons (``reasoning_effort`` set), in full replies and in
    streamed deltas alike: ``{'type': 'text', 'text': ...}`` for the answer and
    ``{'type': 'thinking', 'thinking': [{'type': 'text', 'text': ...}],
    'signature': ...}`` for reasoning. Other chunk types carry no text and are
    skipped.

    Args:
        content: A message's or delta's ``content`` as the SDK parsed it.

    Returns:
        In chunk order: one reasoning part per thinking chunk with text or a
        signature, each marked ``metadata['reasoningSource'] = 'mistral'`` and
        holding its own chunk's signature in ``metadata['thoughtSignature']``;
        and the text, one string per run of adjacent text chunks. Empty text is
        left out, so a plain empty string gives an empty list.
    """
    if isinstance(content, str):
        return [content] if content else []
    if not isinstance(content, list):
        return []
    out: list[Part | str] = []
    for chunk in cast(list[object], content):
        if not isinstance(chunk, Mapping):
            continue
        chunk = cast(Mapping[str, object], chunk)
        if chunk.get('type') == 'text' and isinstance(chunk.get('text'), str):
            text = cast(str, chunk['text'])
            if not text:
                continue
            if out and isinstance(out[-1], str):
                out[-1] += text
            else:
                out.append(text)
        elif chunk.get('type') == 'thinking' and isinstance(chunk.get('thinking'), list):
            signature = chunk.get('signature')
            signature = signature if isinstance(signature, str) and signature else None
            thought: list[str] = []
            for item in cast(list[object], chunk['thinking']):
                if isinstance(item, Mapping):
                    item = cast(Mapping[str, object], item)
                    if item.get('type') == 'text' and isinstance(item.get('text'), str):
                        thought.append(cast(str, item['text']))
            if thought or signature is not None:
                out.append(_mistral_reasoning(''.join(thought), signature))
    return out


def merge_streamed_reasoning(parts: list[Part]) -> list[Part]:
    """Join a stream's Mistral reasoning fragments back into one part per thinking chunk.

    A streamed thinking chunk arrives in many deltas, each read as its own
    reasoning part, and its signature, if any, rides on its last fragment.
    Replayed one part per fragment, the signature would be paired with a
    piece of the text it signs. Runs of adjacent Mistral reasoning parts are
    joined into one, and a fragment carrying a signature closes its part: the
    next fragment starts a new one, so two signed thinking chunks stay two
    parts, each with its own signature, as in a non-streamed reply. Other
    parts are kept as they are.
    """
    merged: list[Part] = []
    run: list[Part] = []

    def flush(signature: str | None = None) -> None:
        if run:
            merged.append(_mistral_reasoning(''.join(p.reasoning or '' for p in run), signature))
            run.clear()

    for part in parts:
        if _is_mistral_reasoning(part):
            run.append(part)
            if (signature := _signature(part)) is not None:
                flush(signature)
            continue
        flush()
        merged.append(part)
    flush()
    return merged


def thinking_chunks(parts: list[Part]) -> list[dict[str, Any]]:
    """Mistral ``thinking`` chunks replaying a model message's reasoning parts.

    Mistral asks for the whole assistant message, reasoning included, on later
    turns; stripping it degrades the answer. Each reasoning part goes back as
    its own chunk, in order, with its own signature, so a signature is never
    paired with text it didn't sign. Only parts read from Mistral's thinking
    chunks (marked ``reasoningSource: 'mistral'``) go back; reasoning another
    model left in the history is dropped, as it is for OpenAI. A part with
    neither text nor a signature has nothing to send and is skipped.

    Args:
        parts: The message's parts.

    Returns:
        The chunks, empty when the message has no Mistral reasoning.
    """
    chunks: list[dict[str, Any]] = []
    for part in parts:
        if not _is_mistral_reasoning(part):
            continue
        text = part.reasoning or ''
        signature = _signature(part)
        if not text and signature is None:
            continue
        chunk: dict[str, Any] = {'type': 'thinking', 'thinking': [{'type': 'text', 'text': text}]}
        if signature is not None:
            chunk['signature'] = signature
        chunks.append(chunk)
    return chunks


class DictMessageAdapter:
    """Adapter for dictionary-based chat message objects with OpenAI-compatible fields."""

    def __init__(self, data: dict) -> None:
        """Initializes the adapter with a dictionary.

        Args:
            data: Dictionary with keys like 'content', 'tool_calls', and 'role'.
        """
        self._data = data

    @property
    def content(self) -> str | None:
        """The 'content' of the message if available.

        Returns:
            The message content or None.
        """
        return self._data.get('content', None)

    @property
    def tool_calls(self) -> list | None:
        """The 'tool_calls' list if present in the message.

        Returns:
            A list of tool calls or None.
        """
        return self._data.get('tool_calls', None)

    @property
    def role(self) -> str | None:
        """The role of the message.

        Returns:
            The role string or None.
        """
        return self._data.get('role', None)

    @property
    def reasoning_content(self) -> str | None:
        """The 'reasoning_content' if present in the message.

        Returns:
            The reasoning content string or None.
        """
        return self._data.get('reasoning_content', None)


class MessageAdapter:
    """Adapter for object-based chat message objects with OpenAI-compatible fields."""

    def __init__(self, data: object) -> None:
        """Initializes the adapter with an object.

        Args:
            data: An object expected to have attributes 'content', 'tool_calls', and 'role'.
        """
        self._data = data

    @property
    def content(self) -> str | None:
        """The 'content' attribute of the message if available.

        Returns:
            The message content or None.
        """
        return getattr(self._data, 'content', None)

    @property
    def tool_calls(self) -> list | None:
        """The 'tool_calls' attribute of the message if available.

        Returns:
            A list of tool calls or None.
        """
        return getattr(self._data, 'tool_calls', None)

    @property
    def role(self) -> str | None:
        """The 'role' attribute of the message if available.

        Returns:
            The role string or None.
        """
        return getattr(self._data, 'role', None)

    @property
    def reasoning_content(self) -> str | None:
        """The 'reasoning_content' attribute if available.

        DeepSeek R1/reasoner models return chain-of-thought reasoning
        in this separate field alongside the regular content.

        Note: Pydantic models (like openai's ChatCompletionMessage) raise
        AttributeError in __getattr__ for unknown fields, so getattr()
        with a default doesn't work. We must catch the exception.

        Returns:
            The reasoning content string or None.
        """
        try:
            return self._data.reasoning_content  # type: ignore[union-attr]
        except AttributeError:
            return None

    @property
    def refusal(self) -> str | None:
        """The 'refusal' attribute of the message if available.

        A model that declines to answer sends the reason it declined here
        rather than as content.

        Returns:
            The refusal string or None.
        """
        return getattr(self._data, 'refusal', None)


ChatCompletionMessageAdapter = DictMessageAdapter | MessageAdapter


_SUPPORTED_IMAGE_MIMES: frozenset[str] = frozenset({
    'image/png',
    'image/jpeg',
    'image/jpg',
    'image/gif',
    'image/webp',
})


@dataclass(frozen=True, slots=True)
class _ParsedDataUrl:
    """Decoded components of an RFC 2397 ``data:`` URL."""

    media_type: str
    charset: str
    is_base64: bool
    raw_payload: str
    data: bytes


def _parse_data_url(url: str) -> _ParsedDataUrl | None:
    """Parse a ``data:`` URL, returning None if the header or payload is malformed."""
    if url[:5].lower() != 'data:' or ',' not in url:
        return None
    header, payload = url[len('data:') :].split(',', 1)
    tokens = [token.strip() for token in header.split(';')]
    media_type = tokens[0].lower() if tokens else ''
    params = tokens[1:]
    is_base64 = bool(params) and params[-1].lower() == 'base64'
    if is_base64:
        params = params[:-1]

    charset = 'utf-8'
    for param in params:
        if '=' in param:
            key, value = param.split('=', 1)
            if key.strip().lower() == 'charset' and value.strip():
                charset = value.strip()

    if is_base64:
        cleaned = re.sub(r'\s+', '', payload)
        try:
            data = base64.b64decode(cleaned, validate=True)
        except (ValueError, TypeError):
            return None
        return _ParsedDataUrl(
            media_type=media_type,
            charset=charset,
            is_base64=True,
            raw_payload=cleaned,
            data=data,
        )

    data = unquote_to_bytes(payload)
    return _ParsedDataUrl(
        media_type=media_type,
        charset=charset,
        is_base64=False,
        raw_payload=payload,
        data=data,
    )


def _decode_text_bytes(data: bytes, charset: str) -> str:
    """Decode bytes with ``charset``, falling back to UTF-8 if the codec is unknown."""
    try:
        return data.decode(charset, errors='replace')
    except LookupError:
        return data.decode('utf-8', errors='replace')


def _omitted_media_note(content_type: str) -> str:
    mime_label = content_type or 'unknown'
    return f'[{mime_label} content omitted: not supported by the model]'


def _convert_tool_response(
    tool_response: ToolResponse,
    *,
    media_supported: bool,
    mistral: bool,
) -> tuple[str, list[dict[str, Any]]]:
    """Convert a ``ToolResponse`` into ``(tool_content_text, trailing_user_media_blocks)``."""
    text_segments: list[str] = []
    media_blocks: list[dict[str, Any]] = []

    if tool_response.output is not None:
        if isinstance(tool_response.output, str):
            if tool_response.output:
                text_segments.append(tool_response.output)
        else:
            text_segments.append(json.dumps(tool_response.output, default=str))

    for item in tool_response.content or []:
        if isinstance(item, Part):
            sub_part = item
        else:
            try:
                sub_part = Part.model_validate(item)
            except ValidationError:
                text_segments.append(json.dumps(item, default=str))
                continue

        if sub_part.text is not None:
            if sub_part.text:
                text_segments.append(sub_part.text)
            continue

        if sub_part.resource is not None:
            text_segments.append(f'Resource: {sub_part.resource.uri}')
            continue

        if sub_part.media is not None:
            url = sub_part.media.url
            is_data_url = url[:5].lower() == 'data:'
            is_http_url = url[:7].lower() == 'http://' or url[:8].lower() == 'https://'
            data_url: _ParsedDataUrl | None = None
            data_url_checked = False

            declared = sub_part.media.content_type or (parse_data_uri_content_type(url) if is_data_url else '')
            content_type = declared.split(';', 1)[0].strip().lower()
            if not content_type:
                if is_data_url:
                    data_url = _parse_data_url(url)
                    data_url_checked = True
                    if data_url is not None and not data_url.is_base64:
                        content_type = 'text/plain'
                elif is_http_url:
                    guessed = mimetypes.guess_type(urlsplit(url).path, strict=False)[0]
                    if guessed:
                        content_type = guessed.lower()

            if content_type.startswith('text/') and is_data_url:
                if not data_url_checked:
                    data_url = _parse_data_url(url)
                if data_url is None:
                    text_segments.append(_omitted_media_note(content_type))
                else:
                    text_segments.append(_decode_text_bytes(data_url.data, data_url.charset))
                continue

            if not media_supported:
                text_segments.append(_omitted_media_note(content_type))
                continue

            if content_type in _SUPPORTED_IMAGE_MIMES:
                if is_data_url:
                    data_url = _parse_data_url(url)
                    if data_url is not None and data_url.is_base64 and data_url.raw_payload:
                        image_mime = 'image/jpeg' if content_type == 'image/jpg' else content_type
                        media_blocks.append({
                            'type': 'image_url',
                            'image_url': {'url': f'data:{image_mime};base64,{data_url.raw_payload}'},
                        })
                        continue
                elif is_http_url:
                    media_blocks.append({'type': 'image_url', 'image_url': {'url': url}})
                    continue

            if content_type == 'application/pdf' and not mistral and is_data_url:
                data_url = _parse_data_url(url)
                if data_url is not None and data_url.is_base64 and data_url.raw_payload:
                    raw_name = (sub_part.metadata or {}).get('filename')
                    filename = raw_name if isinstance(raw_name, str) and raw_name else 'document.pdf'
                    media_blocks.append({
                        'type': 'file',
                        'file': {
                            'file_data': f'data:application/pdf;base64,{data_url.raw_payload}',
                            'filename': filename,
                        },
                    })
                    continue

            if content_type in ('audio/wav', 'audio/mp3', 'audio/mpeg') and not mistral and is_data_url:
                data_url = _parse_data_url(url)
                if data_url is not None and data_url.is_base64 and data_url.raw_payload:
                    audio_format = 'wav' if content_type == 'audio/wav' else 'mp3'
                    media_blocks.append({
                        'type': 'input_audio',
                        'input_audio': {
                            'data': data_url.raw_payload,
                            'format': audio_format,
                        },
                    })
                    continue

            text_segments.append(_omitted_media_note(content_type))
            continue

        if sub_part.data is not None or 'data' in sub_part.model_fields_set:
            text_segments.append(json.dumps(sub_part.data, default=str))
        elif sub_part.custom is not None:
            text_segments.append(json.dumps(sub_part.custom, default=str))

    return '\n'.join(text_segments), media_blocks


class MessageConverter:
    """Converts between internal `Message` objects and OpenAI-compatible chat message dicts."""

    _openai_role_map: dict[Role, str] = {Role.MODEL: 'assistant'}
    _genkit_role_map: dict[str, Role] = {'assistant': Role.MODEL}

    @classmethod
    def _get_openai_role(cls, role: Role | str) -> str:
        """Convert a Role to its OpenAI string representation."""
        if isinstance(role, Role):
            return cls._openai_role_map.get(role, role.value)  # pyright: ignore[reportReturnType]

        if role == 'model':
            return 'assistant'
        return str(role)

    @classmethod
    def to_openai(
        cls,
        message: Message,
        *,
        replay_thinking: bool = False,
        media_supported: bool = True,
        mistral: bool = False,
    ) -> list[dict[str, Any]]:
        """Converts an internal `Message` object to OpenAI-compatible chat messages.

        Handles text, media (images), tool requests, and multipart tool responses.
        When a message contains media, the ``content`` field uses the
        array-of-content-blocks format required by the OpenAI Chat
        Completions API for multimodal requests.

        When a ``Role.TOOL`` message carries media inside one or more tool
        responses, every ``role: 'tool'`` message is emitted first so parallel
        tool calls stay contiguous after the assistant's ``tool_calls``, followed
        by a single trailing ``role: 'user'`` message holding all collected media
        blocks.

        Args:
            message: The internal `Message` instance.
            replay_thinking: Send a model message's Mistral reasoning back as
                leading ``thinking`` chunks in its content, one per reasoning
                part. Off, reasoning is dropped, which is what OpenAI and
                DeepSeek need.
            media_supported: Whether the target model accepts media inputs.
                When False, binary media in tool responses degrades to text notes.
            mistral: Whether the target host is Mistral, which rejects ``file``
                and ``input_audio`` blocks on chat completions.

        Returns:
            A list of OpenAI-compatible message dictionaries.
        """
        content_parts: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        tool_messages: list[dict[str, Any]] = []
        trailing_media: list[dict[str, Any]] = []
        has_media = False

        for part in message.content:
            # Reasoning is not replayed as text. DeepSeek's API rejects it;
            # Mistral gets it back as a thinking chunk (replay_thinking).
            if part.reasoning is not None:
                continue

            if part.text is not None:
                content_parts.append({'type': 'text', 'text': part.text})

            elif part.media is not None:
                has_media = True
                content_parts.append({
                    'type': 'image_url',
                    'image_url': {'url': part.media.url},
                })

            elif part.tool_request is not None:
                tool_calls.append({
                    'id': part.tool_request.ref,
                    'type': 'function',
                    'function': {
                        'name': part.tool_request.name,
                        'arguments': json.dumps(part.tool_request.input),
                    },
                })

            elif part.tool_response is not None:
                tool_call = part.tool_response
                tool_text, media_blocks = _convert_tool_response(
                    tool_call,
                    media_supported=media_supported,
                    mistral=mistral,
                )
                tool_messages.append({
                    'role': cls._get_openai_role(message.role),
                    'tool_call_id': tool_call.ref,
                    'content': tool_text,
                })
                trailing_media.extend(media_blocks)

        result: list[dict[str, Any]] = []

        if content_parts:
            role = cls._get_openai_role(message.role)
            if has_media:
                # Multimodal: content is an array of typed content blocks.
                result.append({'role': role, 'content': content_parts})
            else:
                # Text-only: content is a plain string (matching JS behavior
                # where text-only messages use string content for
                # compatibility with older model endpoints).
                result.append({
                    'role': role,
                    'content': ''.join(p['text'] for p in content_parts),
                })

        if tool_calls:
            result.append({
                'role': cls._get_openai_role(message.role),
                'tool_calls': tool_calls,
            })

        result.extend(tool_messages)
        if trailing_media:
            result.append({
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': 'Tool response media attached.'},
                    *trailing_media,
                ],
            })
        if replay_thinking and message.role == Role.MODEL:
            cls._prepend_thinking(result, message)
        return result

    @classmethod
    def _prepend_thinking(cls, result: list[dict[str, Any]], message: Message) -> None:
        """Put the message's reasoning, as thinking chunks, at the front of its first assistant message."""
        chunks = thinking_chunks(message.content)
        if not chunks:
            return
        role = cls._get_openai_role(message.role)
        target = next((m for m in result if m.get('role') == role), None)
        if target is None:
            result.insert(0, {'role': role, 'content': chunks})
            return
        content = target.get('content')
        if isinstance(content, str):
            target['content'] = [*chunks, {'type': 'text', 'text': content}]
        elif isinstance(content, list):
            target['content'] = [*chunks, *content]
        else:
            target['content'] = chunks

    @classmethod
    def to_genkit(cls, message: ChatCompletionMessageAdapter) -> Message:
        """Converts an OpenAI-style message into a Genkit `Message` object.

        Emits a reasoning part, the content's reasoning and text parts in the
        order they came, and one tool request part per tool call, in that
        order, for whichever of them the message carries.

        Args:
            message: A ChatCompletionMessageAdapter instance.

        Returns:
            A Genkit `Message` object, with empty content when the message
            carries no content, tool calls, or reasoning.
        """
        content: list[Part] = []

        reasoning = message.reasoning_content
        if reasoning:
            content.append(Part.from_reasoning(reasoning))

        for item in reply_content(message.content):
            content.append(cls.text_part_to_genkit(item) if isinstance(item, str) else item)

        for tool_call in message.tool_calls or []:
            content.append(cls.tool_call_to_genkit(tool_call, args_parser=json.loads))

        role = message.role or Role.MODEL
        return Message(role=cls._genkit_role_map.get(role, role), content=content)

    @classmethod
    def text_part_to_genkit(cls, content: str) -> Part:
        """Converts plain text to a Genkit `Part`.

        Args:
            content: The text content.

        Returns:
            A `Part` instance containing the text.
        """
        return Part.from_text(content)

    @classmethod
    def tool_call_to_genkit(
        cls, tool_call: object, args_segment: str | None = None, args_parser: Callable[[str], dict] | None = None
    ) -> Part:
        """Converts a tool call into a Genkit `Part`.

        Args:
            tool_call: The tool call object containing function info.
            args_segment: Optional pre-parsed arguments string.
            args_parser: Optional parser to deserialize arguments.

        Returns:
            A `Part` instance containing a `ToolRequest`.
        """
        # Get function info from tool_call (could be dict or object)
        if hasattr(tool_call, 'function') and hasattr(tool_call, 'id'):
            func = tool_call.function  # pyright: ignore[reportAttributeAccessIssue]
            tool_id = tool_call.id  # pyright: ignore[reportAttributeAccessIssue]
            func_name = func.name if hasattr(func, 'name') else ''
            func_args = func.arguments if hasattr(func, 'arguments') else ''
        else:
            # Assume dict-like access
            func = tool_call.get('function', {})  # type: ignore[attr-defined]
            tool_id = tool_call.get('id', '')  # type: ignore[attr-defined]
            func_name = func.get('name', '')
            func_args = func.get('arguments', '')

        # args can be str from streaming or parsed dict from args_parser
        default_args = str(func_args) if func_args else ''
        args_input: str | dict[str, Any] | None = args_segment if args_segment is not None else default_args
        if args_parser and isinstance(args_input, str):
            args_input = args_parser(args_input) if args_input else {}

        return Part(
            tool_request=ToolRequest(
                ref=str(tool_id) if tool_id else None,
                name=str(func_name) if func_name else '',
                input=args_input,
            )
        )
