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

"""Utility functions and converters for Google GenAI plugin.

Edge Cases
----------
The following edge cases have been discovered through testing and should be
kept in mind when modifying media handling or tool conversion logic:

1. **YouTube URLs must not be downloaded** (``_GEMINI_NATIVE_HOSTS``):
   YouTube watch pages (``https://www.youtube.com/watch?v=...``) serve HTML
   content, not raw video. Downloading them produces ``text/html; charset=utf-8``
   inline data, which the Gemini API rejects with ``400 INVALID_ARGUMENT:
   Unsupported MIME type``. The Gemini API natively resolves YouTube URLs when
   passed as ``file_data``, so they must bypass the download path. This matches
   the JS plugin's ``downloadRequestMedia`` middleware filter.

2. **Gemini Files API URLs must not be downloaded**:
   URLs from ``generativelanguage.googleapis.com`` (the Files API) are
   server-side references. Downloading them is unnecessary and would require
   authentication. They are passed through as ``file_data``.

3. **Tool inputs that aren't objects ride under an ``input`` field**:
   Gemini reads a tool's parameters as named fields and always sends call
   arguments as an object, so a bare ``{'type': 'number'}`` looks like a tool
   that takes nothing. A non-object input is declared as
   ``{'input': <schema>}``, unwrapped from ``args['input']`` when the model
   calls the tool, and re-wrapped when an earlier call is sent back in history.

4. **GoogleSearch vs GoogleSearchRetrieval type mismatch**:
   The ``google.genai`` SDK's ``Tool.google_search`` field expects a
   ``GoogleSearch`` object, not the legacy ``GoogleSearchRetrieval``. Using
   the wrong type produces a silent type mismatch warning.
"""

import base64
import binascii
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast
from urllib.parse import urlparse, urlsplit, urlunsplit

import httpx
from genkit_google_genai._tool_response_content import (
    decode_data_url_text,
    is_data_url,
    is_gemini_tool_result_mime_type,
    is_inline_text_media,
    media_mime_type,
    normalize_mime_type,
    normalize_tool_content_item,
    parse_data_url,
    tool_content_note,
)
from google import genai

from genkit import GenkitError, Part, get_logger
from genkit.model import ToolRequest, ToolResponse
from genkit.plugin_api import loop_local_client

logger = get_logger(__name__)

# URL-safe alphabet to standard, ASCII whitespace removed. google-genai's own
# JSON dump writes URL-safe base64, and so does Gemini's documented
# `skip_thought_signature_validator` placeholder.
_SIGNATURE_TO_STD_B64 = str.maketrans('-_', '+/', ' \t\r\n\f\v')


# TODO(#4360): Replace with downloadRequestMedia middleware.
# Some media hosts (Wikipedia, for one) answer 403 to requests without a real
# User-Agent.
@loop_local_client
def _media_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers={
            'User-Agent': 'Genkit/1.0 (https://github.com/genkit-ai/genkit; genkit@google.com)',
            'Accept-Encoding': 'identity',
        },
        follow_redirects=True,
    )


# The field a non-object tool input rides under on the wire.
TOOL_INPUT_FIELD = 'input'


@dataclass(frozen=True)
class ToolWire:
    """One tool as declared to Gemini this turn."""

    original_name: str
    wire_name: str
    wrapped: bool


class ToolTable:
    """Per-request map from Gemini wire names back to the tools we declared."""

    def __init__(self, entries: Sequence[ToolWire] = ()) -> None:
        self._by_wire = {e.wire_name: e for e in entries}
        self._by_original = {e.original_name: e for e in entries}

    def for_wire(self, name: str) -> ToolWire | None:
        return self._by_wire.get(name)

    def for_original(self, name: str) -> ToolWire | None:
        return self._by_original.get(name)


def _function_response_part(part: genai.types.Part) -> genai.types.FunctionResponsePart | None:
    """Media from a converted Genkit part, in the FunctionResponse.parts shape.

    Gemini's FunctionResponse.parts wire format only accepts media attachments
    (inline bytes or file URI). Non-media parts (text, data, reasoning) are
    omitted here.
    """
    if part.inline_data and part.inline_data.data is not None:
        return genai.types.FunctionResponsePart.from_bytes(
            data=part.inline_data.data,
            mime_type=part.inline_data.mime_type or 'application/octet-stream',
        )
    if part.file_data and part.file_data.file_uri:
        return genai.types.FunctionResponsePart.from_uri(
            file_uri=part.file_data.file_uri,
            mime_type=normalize_mime_type(part.file_data.mime_type) or None,
        )
    logger.debug('Skipping non-media part for FunctionResponse.parts: %s', part)
    return None


def _media_from_function_response_part(part: genai.types.FunctionResponsePart) -> dict[str, object] | None:
    """Wire media dict from a FunctionResponse.parts item."""
    if part.inline_data and part.inline_data.data is not None:
        b64_data = base64.b64encode(part.inline_data.data).decode('utf-8')
        mime = part.inline_data.mime_type or 'application/octet-stream'
        return {'media': {'url': f'data:{mime};base64,{b64_data}', 'contentType': mime}}
    if part.file_data and part.file_data.file_uri:
        media: dict[str, object] = {'url': part.file_data.file_uri}
        if part.file_data.mime_type:
            media['contentType'] = part.file_data.mime_type
        return {'media': media}
    return None


class PartConverter:
    """Converts content parts between Genkit's internal representation and Gemini's API format.

    This class provides static methods to facilitate the translation of various
    content types (text, tool requests/responses, media, custom data) into the
    `genai.types.Part` format required by the Gemini API, and vice-versa.

    Attributes:
        EXECUTABLE_CODE (str): Key for executable code within custom parts.
        CODE_EXECUTION_RESULT (str): Key for code execution results within custom parts.
        OUTCOME (str): Key for execution outcome within code execution results.
        OUTPUT (str): Key for output within code execution results.
        LANGUAGE (str): Key for programming language within executable code.
        CODE (str): Key for code string within executable code.
        DATA (str): Prefix used for inline data URLs.
    """

    EXECUTABLE_CODE = 'executableCode'
    CODE_EXECUTION_RESULT = 'codeExecutionResult'
    OUTCOME = 'outcome'
    OUTPUT = 'output'
    LANGUAGE = 'language'
    CODE = 'code'
    DATA = 'data:'

    # Hostnames that the Gemini API can natively resolve via file_data.
    # These must NOT be downloaded and inlined — the API handles them directly.
    # Matches the JS plugin's downloadRequestMedia filter (gemini.ts).
    _GEMINI_NATIVE_HOSTS: frozenset[str] = frozenset({
        'generativelanguage.googleapis.com',
        'www.youtube.com',
        'youtube.com',
        'youtu.be',
    })

    @classmethod
    async def to_gemini(
        cls, part: Part, *, tools: ToolTable | None = None
    ) -> genai.types.Part | list[genai.types.Part]:
        """Maps a Genkit Part to a Gemini Part.

        This method inspects the root type of the Genkit Part and converts it
        into the corresponding `genai.types.Part` structure, which includes
        text, function calls, function responses, inline media data, or custom
        parts.

        Args:
            part: The Genkit Part object to convert.
            tools: Tools declared this turn; drives wrap and wire names.

        Returns:
            A `genai.types.Part` object representing the converted content.
        """
        signature = cls._extract_thought_signature(part.metadata)
        if part.text is not None:
            text = part.text if signature is not None else (part.text or ' ')
            return genai.types.Part(text=text, thought_signature=signature)
        if part.tool_request is not None:
            args = part.tool_request.input
            entry = tools.for_original(part.tool_request.name) if tools else None
            if entry and entry.wrapped:
                # declared wrapped: always send {input: value}, None included,
                # so a second turn doesn't send args=None to a required field
                args = {TOOL_INPUT_FIELD: args}
            elif args is not None and not isinstance(args, dict):
                # Gemini rejects call args that aren't an object, so a string
                # from history (Any tool, or a tool dropped from this turn)
                # still goes under input
                args = {TOOL_INPUT_FIELD: args}
            wire_name = entry.wire_name if entry else part.tool_request.name.replace('/', '__')
            # Round-trip the call id when we have one so the model can correlate
            # tool responses to the original request.
            return genai.types.Part(
                function_call=genai.types.FunctionCall(
                    name=wire_name,
                    args=args,
                    id=part.tool_request.ref,
                ),
                thought_signature=signature,
            )
        if part.reasoning is not None:
            return genai.types.Part(
                thought=True,
                text=part.reasoning,
                thought_signature=signature,
            )
        if part.tool_response is not None:
            tool_response = part.tool_response
            tool_output = tool_response.output

            # `FunctionResponse.parts` only accepts inline/file media: media
            # Gemini accepts goes there, while text, inline text/* files,
            # resources, and unsupported/malformed media fold into
            # `response['text']` so the model sees everything in one result.
            fn_media: list[genai.types.FunctionResponsePart] = []
            content_texts: list[str] = []
            if tool_response.content:
                for item in tool_response.content:
                    normalized = normalize_tool_content_item(item)
                    if isinstance(normalized, str):
                        content_texts.append(normalized)
                        continue
                    genkit_part = normalized
                    if genkit_part.text is not None:
                        content_texts.append(genkit_part.text)
                    elif genkit_part.media is not None:
                        mime_type = media_mime_type(genkit_part.media)
                        url = genkit_part.media.url
                        if is_inline_text_media(mime_type, url):
                            decoded = decode_data_url_text(url)
                            content_texts.append(decoded if decoded is not None else tool_content_note(genkit_part))
                        elif is_data_url(url):
                            if not mime_type or not is_gemini_tool_result_mime_type(mime_type):
                                content_texts.append(tool_content_note(genkit_part))
                            else:
                                parsed = parse_data_url(url)
                                if parsed is None or not parsed[1]:
                                    content_texts.append(tool_content_note(genkit_part))
                                else:
                                    url_mime, raw = parsed
                                    fn_media.append(
                                        genai.types.FunctionResponsePart.from_bytes(
                                            data=raw,
                                            mime_type=mime_type or url_mime,
                                        )
                                    )
                        elif url.strip() and is_gemini_tool_result_mime_type(mime_type):
                            try:
                                converted = await cls.to_gemini(genkit_part)
                                items = converted if isinstance(converted, list) else [converted]
                                added = False
                                for gemini_part in items:
                                    if gemini_part.inline_data and gemini_part.inline_data.data is not None:
                                        resolved_mime = normalize_mime_type(gemini_part.inline_data.mime_type)
                                        if not gemini_part.inline_data.data or not is_gemini_tool_result_mime_type(
                                            resolved_mime
                                        ):
                                            continue
                                        if resolved_mime != gemini_part.inline_data.mime_type:
                                            gemini_part = genai.types.Part(
                                                inline_data=genai.types.Blob(
                                                    mime_type=resolved_mime or 'application/octet-stream',
                                                    data=gemini_part.inline_data.data,
                                                )
                                            )
                                    media = _function_response_part(gemini_part)
                                    if media is not None:
                                        fn_media.append(media)
                                        added = True
                                if not added:
                                    content_texts.append(tool_content_note(genkit_part))
                            except Exception as exc:
                                logger.debug('Degrading tool-response media part to note: %s', exc)
                                content_texts.append(tool_content_note(genkit_part))
                        else:
                            content_texts.append(tool_content_note(genkit_part))
                    else:
                        content_texts.append(tool_content_note(genkit_part))

            # Older tools that don't fill in tool_response.content stash media
            # as data URLs inside output['content'] instead. Gated on
            # `not tool_response.content` so a text-only tool_response.content
            # alongside a dict output holding 'content' is not mutated.
            if not tool_response.content and isinstance(tool_output, dict) and 'content' in tool_output:
                content_list = tool_output['content']
                if isinstance(content_list, list):
                    clean_output = {k: v for k, v in tool_output.items() if k != 'content'}
                    for item in content_list:
                        if isinstance(item, dict) and 'media' in item:
                            media_info = item['media']
                            url = media_info.get('url') or ''
                            content_type = normalize_mime_type(
                                media_info.get('contentType') or media_info.get('content_type')
                            )
                            if is_data_url(url):
                                parsed = parse_data_url(url)
                                if parsed is not None and parsed[1]:
                                    url_mime, data = parsed
                                    fn_media.append(
                                        genai.types.FunctionResponsePart.from_bytes(
                                            data=data,
                                            mime_type=content_type or url_mime or 'application/octet-stream',
                                        )
                                    )
                    if fn_media:
                        tool_output = clean_output

            # Gemini's FunctionResponse requires a dict-shaped ``response``,
            # but a tool can legitimately hand back any JSON value (string,
            # list, int, None, ...). Envelope it as ``{name, content?, text?}``
            # so the wire payload is always a dict; the inbound converter
            # unwraps the same envelope so callers see the original values.
            response_entry = tools.for_original(tool_response.name) if tools else None
            gemini_tool_name = response_entry.wire_name if response_entry else tool_response.name.replace('/', '__')
            response_payload: dict[str, Any] = {'name': gemini_tool_name}
            if tool_output is not None or not tool_response.content:
                response_payload['content'] = tool_output
            if content_texts:
                response_payload['text'] = '\n'.join(content_texts)
            return genai.types.Part(
                function_response=genai.types.FunctionResponse(
                    id=tool_response.ref,
                    name=gemini_tool_name,
                    response=response_payload,
                    parts=fn_media or None,
                )
            )
        if part.media is not None:
            url = part.media.url
            if is_data_url(url):
                # Extract mime type and data from data:mime_type;base64,data
                metadata, data_str = url.split(',', 1)
                mime_type = part.media.content_type or metadata.split(':', 1)[1].split(';', 1)[0]
                data = base64.b64decode(data_str)

                return genai.types.Part(
                    inline_data=genai.types.Blob(
                        mime_type=mime_type,
                        data=data,
                    ),
                    thought_signature=signature,
                )

            if url.startswith('http'):
                # URLs from hosts the Gemini API can natively resolve (YouTube,
                # Files API) are passed as file_data — downloading them would
                # fetch HTML pages instead of actual media content.
                if cls._is_gemini_native_url(url):
                    return genai.types.Part(
                        file_data=genai.types.FileData(
                            mime_type=part.media.content_type,
                            file_uri=url,
                        ),
                        thought_signature=signature,
                    )

                # TODO(#4360): Replace inline download with downloadRequestMedia
                # middleware (JS parity) once model middleware is implemented.
                # The Gemini API cannot fetch arbitrary HTTP URLs via file_uri,
                # so we must download the content and send it as inline_data.
                data, mime_type = await cls._download_image(url)
                mime_type = (
                    normalize_mime_type(mime_type) or normalize_mime_type(part.media.content_type) or 'image/jpeg'
                )
                return genai.types.Part(
                    inline_data=genai.types.Blob(
                        mime_type=mime_type,
                        data=data,
                    ),
                    thought_signature=signature,
                )

            # Non-HTTP, non-data URIs (e.g. gs://, Files API URIs) are
            # passed through as file_data — the Gemini API can resolve these.
            return genai.types.Part(
                file_data=genai.types.FileData(
                    mime_type=part.media.content_type,
                    file_uri=url,
                ),
                thought_signature=signature,
            )
        if part.custom is not None:
            return cls._to_gemini_custom(part)
        # Default fallback for unknown part types
        return genai.types.Part()

    @classmethod
    def _to_gemini_custom(cls, part: Part) -> genai.types.Part:
        """Converts a Genkit CustomPart into a Gemini Part.

        This internal helper method handles the conversion of custom part types,
        specifically `executableCode` and `codeExecutionResult`, into their
        corresponding Gemini Part representations.

        Args:
            part: The Genkit Part with a custom payload to convert.

        Returns:
            A `genai.types.Part` object representing the converted custom content.
        """
        signature = cls._extract_thought_signature(part.metadata)
        if part.custom and cls.EXECUTABLE_CODE in part.custom:
            custom_data = cast(dict, part.custom)
            return genai.types.Part(
                executable_code=genai.types.ExecutableCode(
                    code=custom_data[cls.EXECUTABLE_CODE][cls.CODE],
                    language=custom_data[cls.EXECUTABLE_CODE][cls.LANGUAGE],
                ),
                thought_signature=signature,
            )
        if part.custom and cls.CODE_EXECUTION_RESULT in part.custom:
            custom_data = cast(dict, part.custom)
            return genai.types.Part(
                code_execution_result=genai.types.CodeExecutionResult(
                    outcome=custom_data[cls.CODE_EXECUTION_RESULT][cls.OUTCOME],
                    output=custom_data[cls.CODE_EXECUTION_RESULT][cls.OUTPUT],
                ),
                thought_signature=signature,
            )
        return genai.types.Part()

    @classmethod
    def from_gemini(cls, part: genai.types.Part, *, tools: ToolTable | None = None) -> Part:
        """Maps a Gemini Part back to a Genkit Part.

        This method inspects the type of the Gemini Part and converts it into
        the corresponding Genkit Part structure, handling text, function calls,
        function responses, inline media data, executable code, and code execution results.

        Args:
            part: The `genai.types.Part` object to convert.
            tools: Tools declared this turn; drives unwrap and original names.

        Returns:
            A Genkit `Part` object representing the converted content.
        """
        if part.thought:
            return Part.from_reasoning(part.text or '', metadata=cls._encode_thought_signature(part.thought_signature))
        signature = cls._encode_thought_signature(part.thought_signature)
        if part.text is not None:
            # Gemini 3 signs text parts too; dropping the signature breaks the next turn.
            return Part.from_text(part.text, metadata=signature)
        if part.function_call:
            # Tool refs come only from the model's call id. A synthetic part
            # index isn't unique across turns, so resume can't tell repeated
            # calls to the same tool apart.
            wire_name = part.function_call.name or ''
            entry = tools.for_wire(wire_name) if tools else None
            name = entry.original_name if entry else wire_name.replace('__', '/')
            args: object = part.function_call.args if part.function_call.args is not None else {}
            # only tools we declared wrapped are unwrapped, so an object tool
            # with its own `input` field still gets all of its args
            if entry and entry.wrapped and isinstance(args, dict) and TOOL_INPUT_FIELD in args:
                # a stray key next to input is ignored, same as an object tool
                # ignoring a field the model added that the tool never declared
                args = args[TOOL_INPUT_FIELD]
            return Part(
                tool_request=ToolRequest(
                    ref=getattr(part.function_call, 'id', None),
                    name=name,
                    input=args,
                ),
                metadata=cls._encode_thought_signature(part.thought_signature),
            )
        if part.function_response:
            # If the model echoes back the ``{name, content?, text?}`` envelope
            # we used on the outbound side, peel it off losslessly so callers
            # see the original output and any folded text in content.
            raw_response = part.function_response.response
            content: list[dict[str, object]] = []
            if (
                isinstance(raw_response, dict)
                and 'name' in raw_response
                and part.function_response.name is not None
                and raw_response.get('name') == part.function_response.name
                and set(raw_response.keys()) <= {'name', 'content', 'text'}
                and ('text' not in raw_response or isinstance(raw_response['text'], str))
            ):
                output = raw_response.get('content')
                if 'text' in raw_response:
                    content.append({'text': raw_response['text']})
            else:
                output = raw_response
            # FunctionResponse.parts stay on the same tool result as content.
            for fr_part in part.function_response.parts or []:
                media = _media_from_function_response_part(fr_part)
                if media is not None:
                    content.append(media)
            response_wire = part.function_response.name or ''
            response_entry = tools.for_wire(response_wire) if tools else None
            return Part(
                tool_response=ToolResponse(
                    ref=getattr(part.function_response, 'id', None),
                    name=response_entry.original_name if response_entry else response_wire.replace('__', '/'),
                    output=output,
                    content=content or None,
                )
            )
        if part.inline_data and part.inline_data.data:
            b64_data = base64.b64encode(part.inline_data.data).decode('utf-8')
            return Part.from_media(
                f'data:{part.inline_data.mime_type};base64,{b64_data}',
                content_type=part.inline_data.mime_type,
                metadata=signature,
            )
        if part.file_data and part.file_data.file_uri:
            return Part.from_media(part.file_data.file_uri, content_type=part.file_data.mime_type, metadata=signature)
        if part.executable_code:
            # Enum members aren't JSON; keep the wire string (PYTHON, OUTCOME_OK).
            return Part.from_custom(
                {
                    cls.EXECUTABLE_CODE: {
                        cls.LANGUAGE: _enum_value(part.executable_code.language),
                        cls.CODE: part.executable_code.code,
                    }
                },
                metadata=signature,
            )
        if part.code_execution_result:
            return Part.from_custom(
                {
                    cls.CODE_EXECUTION_RESULT: {
                        cls.OUTCOME: _enum_value(part.code_execution_result.outcome),
                        cls.OUTPUT: part.code_execution_result.output,
                    }
                },
                metadata=signature,
            )
        if part.thought_signature:
            # A signature with no content (streaming sends these at the end of a
            # non-thinking turn): keep as signed empty text so replay doesn't
            # invent thought=True and _coalesce_stream_parts folds it onto text.
            return Part.from_text('', metadata=signature)

        return Part.from_text('')

    @classmethod
    def _extract_thought_signature(cls, metadata: dict[str, Any] | None) -> bytes | None:
        """Decode ``metadata.thoughtSignature``: standard or URL-safe base64, padded or not.

        An undecodable signature is dropped with a warning rather than failing
        the request: text and media parts don't need one, and Gemini reports a
        missing signature itself where it does.
        """
        thought_sig = metadata.get('thoughtSignature') if metadata else None
        if not isinstance(thought_sig, str):
            return None
        normalized = thought_sig.translate(_SIGNATURE_TO_STD_B64)
        normalized += '=' * (-len(normalized) % 4)
        try:
            return base64.b64decode(normalized, validate=True)
        except (binascii.Error, ValueError):
            logger.warning('Dropping part metadata.thoughtSignature: not valid base64')
            return None

    @classmethod
    def _encode_thought_signature(cls, thought_signature: bytes | None) -> dict[str, Any] | None:
        """Encodes the thought signature into metadata format."""
        if thought_signature:
            return {'thoughtSignature': base64.b64encode(thought_signature).decode('utf-8')}
        return None

    @classmethod
    def _is_gemini_native_url(cls, url: str) -> bool:
        """Returns True if the Gemini API can natively resolve this URL.

        YouTube and Gemini Files API URLs are handled server-side by the
        Gemini API via ``file_data``.  Downloading them would fetch HTML
        pages (YouTube) or require authentication (Files API) instead of
        the actual media content.

        Args:
            url: An HTTP/HTTPS URL to check.

        Returns:
            True if the URL's hostname is in ``_GEMINI_NATIVE_HOSTS``.
        """
        try:
            hostname = urlparse(url).hostname or ''
            return hostname in cls._GEMINI_NATIVE_HOSTS
        except ValueError:
            return False

    @classmethod
    async def _download_image(cls, url: str) -> tuple[bytes, str | None]:
        """Downloads media content from a URL and returns raw bytes with MIME type.

        Redirects are followed and private or loopback addresses are not
        blocked, so apps that pass end-user URLs here should vet them first;
        upfront vetting of the initial URL does not cover 302 redirects to
        loopback or link-local addresses (such as ``169.254.169.254``).

        Args:
            url: The URL to download.

        Returns:
            A tuple containing the content (bytes) and its MIME type (str or None).

        Raises:
            GenkitError: INVALID_ARGUMENT if the body is larger than 20MB,
                if the host sends a compressed ``Content-Encoding``, or when
                the media host answers with a 4xx other than 408/429.
            httpx.HTTPStatusError: A 5xx, 408, or 429 from the media host, left
                raw. It is not Gemini's failure, so Fallback must not switch
                models over it (the next model needs the same URL); Retry
                still tries again. The Ollama plugin does the same.
            httpx.TransportError: A timeout or transport failure, left
                unclassified because it may pass on retry.
        """
        client = _media_client()
        async with client.stream('GET', url, timeout=60.0) as response:
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as e:
                code = e.response.status_code
                where = _redact_url(str(e.request.url))
                sanitized = httpx.HTTPStatusError(
                    f'HTTP {code} for {where}',
                    request=e.request,
                    response=e.response,
                )
                if 400 <= code < 500 and code not in (408, 429):
                    raise GenkitError(
                        status='INVALID_ARGUMENT',
                        message=f'Could not download request media (HTTP {code} for {where})',
                        cause=sanitized,
                    ) from sanitized
                raise sanitized from None
            encoding = response.headers.get('content-encoding', '').strip().lower()
            if encoding not in ('', 'identity'):
                raise GenkitError(
                    status='INVALID_ARGUMENT',
                    message=(
                        f'media at {_redact_url(url)} sent unsupported '
                        f'Content-Encoding {encoding!r}; expected uncompressed bytes'
                    ),
                )
            declared = response.headers.get('content-length', '')
            if declared.isdigit() and int(declared) > _MAX_MEDIA_DOWNLOAD_BYTES:
                raise _media_too_large(url)
            body = bytearray()
            chunks = response.aiter_bytes() if response.is_stream_consumed else response.aiter_raw()
            async for chunk in chunks:
                body.extend(chunk)
                if len(body) > _MAX_MEDIA_DOWNLOAD_BYTES:
                    raise _media_too_large(url)
            return bytes(body), response.headers.get('content-type')


# A truncated image or video is a corrupt file, so a URL over the cap fails
# instead of sending the first 20MB.
_MAX_MEDIA_DOWNLOAD_BYTES = 20 * 1024 * 1024


def _redact_url(url: str) -> str:
    # Signed URLs carry credentials in the query string, so error messages only name host and path.
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc.rpartition('@')[2], parts.path, '', ''))


def _enum_value(value: object) -> object:
    """The wire value of a google-genai enum member; anything else unchanged."""
    return getattr(value, 'value', value)


def _media_too_large(url: str) -> GenkitError:
    return GenkitError(status='INVALID_ARGUMENT', message=f'media at {_redact_url(url)} is larger than 20MB')
