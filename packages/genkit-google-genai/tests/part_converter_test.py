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

"""Tests for PartConverter utility functions.

These tests verify the edge cases documented in the utils.py module docstring,
particularly around URL classification and media part conversion.
"""

from collections.abc import Callable
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from genkit_google_genai._models._utils import PartConverter
from google import genai

from genkit import GenkitError, Part
from genkit.model import ToolRequest, ToolResponse


class TestIsGeminiNativeUrl:
    """Tests for _is_gemini_native_url hostname classification."""

    def test_youtube_www(self) -> None:
        """YouTube www subdomain is natively resolved."""
        got = PartConverter._is_gemini_native_url('https://www.youtube.com/watch?v=abc123')
        if not got:
            pytest.fail(f'_is_gemini_native_url(www.youtube.com) = {got}, want True')

    def test_youtube_bare(self) -> None:
        """YouTube bare domain is natively resolved."""
        got = PartConverter._is_gemini_native_url('https://youtube.com/watch?v=abc123')
        if not got:
            pytest.fail(f'_is_gemini_native_url(youtube.com) = {got}, want True')

    def test_youtu_be_short(self) -> None:
        """YouTube short URL is natively resolved."""
        got = PartConverter._is_gemini_native_url('https://youtu.be/abc123')
        if not got:
            pytest.fail(f'_is_gemini_native_url(youtu.be) = {got}, want True')

    def test_files_api(self) -> None:
        """Gemini Files API URLs are natively resolved."""
        got = PartConverter._is_gemini_native_url('https://generativelanguage.googleapis.com/v1beta/files/abc123')
        if not got:
            pytest.fail(f'_is_gemini_native_url(generativelanguage.googleapis.com) = {got}, want True')

    def test_arbitrary_http_not_native(self) -> None:
        """Arbitrary HTTP URLs are NOT natively resolved."""
        got = PartConverter._is_gemini_native_url('https://example.com/image.jpg')
        if got:
            pytest.fail(f'_is_gemini_native_url(example.com) = {got}, want False')

    def test_wikipedia_not_native(self) -> None:
        """Wikipedia URLs are NOT natively resolved — they require download."""
        got = PartConverter._is_gemini_native_url('https://upload.wikimedia.org/image.jpg')
        if got:
            pytest.fail(f'_is_gemini_native_url(wikimedia.org) = {got}, want False')

    def test_invalid_url_returns_false(self) -> None:
        """Malformed URLs return False instead of raising."""
        got = PartConverter._is_gemini_native_url('not-a-url')
        if got:
            pytest.fail(f'_is_gemini_native_url(not-a-url) = {got}, want False')

    def test_empty_string_returns_false(self) -> None:
        """Empty string returns False."""
        got = PartConverter._is_gemini_native_url('')
        if got:
            pytest.fail(f'_is_gemini_native_url("") = {got}, want False')


class TestToGeminiMediaPart:
    """Tests for to_gemini media part conversion with native URL handling."""

    @pytest.mark.asyncio
    async def test_youtube_url_uses_file_data(self) -> None:
        """YouTube URLs are passed as file_data, NOT downloaded."""
        part = Part.from_media('https://www.youtube.com/watch?v=abc', content_type='video/mp4')

        result = await PartConverter.to_gemini(part)

        # Narrow to a single Part for attribute access.
        assert isinstance(result, genai.types.Part)
        # Must use file_data, not inline_data
        assert result.file_data is not None, 'YouTube URL should produce file_data, not inline_data'
        if result.inline_data is not None:
            pytest.fail('YouTube URL should NOT produce inline_data')
        if result.file_data.file_uri != 'https://www.youtube.com/watch?v=abc':
            pytest.fail(f'file_uri = {result.file_data.file_uri}, want original URL')
        if result.file_data.mime_type != 'video/mp4':
            pytest.fail(f'mime_type = {result.file_data.mime_type}, want video/mp4')

    @pytest.mark.asyncio
    async def test_youtu_be_short_url_uses_file_data(self) -> None:
        """Short youtu.be URLs are passed as file_data."""
        part = Part.from_media('https://youtu.be/abc', content_type='video/mp4')

        result = await PartConverter.to_gemini(part)

        assert isinstance(result, genai.types.Part)
        assert result.file_data is not None, 'youtu.be URL should produce file_data'
        if result.file_data.file_uri != 'https://youtu.be/abc':
            pytest.fail(f'file_uri = {result.file_data.file_uri}, want original URL')

    @pytest.mark.asyncio
    async def test_files_api_url_uses_file_data(self) -> None:
        """Gemini Files API URLs are passed as file_data."""
        url = 'https://generativelanguage.googleapis.com/v1beta/files/abc123'
        part = Part.from_media(url, content_type='video/mp4')

        result = await PartConverter.to_gemini(part)

        assert isinstance(result, genai.types.Part)
        assert result.file_data is not None, 'Files API URL should produce file_data'
        if result.file_data.file_uri != url:
            pytest.fail(f'file_uri = {result.file_data.file_uri}, want original URL')

    @pytest.mark.asyncio
    async def test_regular_http_url_downloads_inline(self) -> None:
        """Regular HTTP URLs are downloaded and sent as inline_data."""
        part = Part.from_media('https://example.com/photo.jpg', content_type='image/jpeg')

        mock_data = b'\x89PNG\r\n'
        with patch.object(
            PartConverter,
            '_download_image',
            new_callable=AsyncMock,
            return_value=(mock_data, 'image/jpeg'),
        ) as mock_download:
            result = await PartConverter.to_gemini(part)

            mock_download.assert_called_once_with('https://example.com/photo.jpg')

        assert isinstance(result, genai.types.Part)
        assert result.inline_data is not None, 'Regular HTTP URL should produce inline_data'
        if result.inline_data.data != mock_data:
            pytest.fail('inline_data.data should contain downloaded bytes')

    @pytest.mark.asyncio
    async def test_gs_uri_uses_file_data(self) -> None:
        """gs:// URIs are passed through as file_data (not downloaded)."""
        part = Part.from_media('gs://bucket/video.mp4', content_type='video/mp4')

        result = await PartConverter.to_gemini(part)

        assert isinstance(result, genai.types.Part)
        assert result.file_data is not None, 'gs:// URI should produce file_data'
        if result.file_data.file_uri != 'gs://bucket/video.mp4':
            pytest.fail(f'file_uri = {result.file_data.file_uri}, want original URI')

    @pytest.mark.asyncio
    async def test_data_uri_uses_inline_data(self) -> None:
        """data: URIs are decoded and sent as inline_data."""
        import base64

        raw = b'hello'
        b64 = base64.b64encode(raw).decode('utf-8')
        url = f'data:text/plain;base64,{b64}'
        part = Part.from_media(url, content_type='text/plain')

        result = await PartConverter.to_gemini(part)

        assert isinstance(result, genai.types.Part)
        assert result.inline_data is not None, 'data: URI should produce inline_data'
        if result.inline_data.data != raw:
            pytest.fail(f'inline_data.data = {result.inline_data.data!r}, want {raw!r}')
        if result.inline_data.mime_type != 'text/plain':
            pytest.fail(f'mime_type = {result.inline_data.mime_type}, want text/plain')


class TestFunctionCallRef:
    """Tool-request refs come from the model's call id, not a part index."""

    def test_from_gemini_uses_function_call_id(self) -> None:
        part = genai.types.Part(
            function_call=genai.types.FunctionCall(
                id='call-abc',
                name='write_file',
                args={'file_path': 'a.py', 'content': 'hi'},
            )
        )
        got = PartConverter.from_gemini(part)
        assert got.tool_request is not None
        if got.tool_request.ref != 'call-abc':
            pytest.fail(f'ref = {got.tool_request.ref!r}, want call-abc')
        if got.tool_request.name != 'write_file':
            pytest.fail(f'name = {got.tool_request.name!r}, want write_file')

    def test_from_gemini_leaves_ref_unset_when_model_omits_id(self) -> None:
        part = genai.types.Part(
            function_call=genai.types.FunctionCall(
                name='write_file',
                args={'file_path': 'a.py', 'content': 'hi'},
            )
        )
        got = PartConverter.from_gemini(part)
        assert got.tool_request is not None
        if got.tool_request.ref is not None:
            pytest.fail(f'ref = {got.tool_request.ref!r}, want None')

    @pytest.mark.asyncio
    async def test_to_gemini_round_trips_ref_as_function_call_id(self) -> None:
        part = Part(
            tool_request=ToolRequest(
                name='write_file',
                ref='call-abc',
                input={'file_path': 'a.py', 'content': 'hi'},
            )
        )
        got = await PartConverter.to_gemini(part)
        assert isinstance(got, genai.types.Part)
        assert got.function_call is not None
        if got.function_call.id != 'call-abc':
            pytest.fail(f'function_call.id = {got.function_call.id!r}, want call-abc')

    @pytest.mark.asyncio
    async def test_to_gemini_omits_id_when_ref_unset(self) -> None:
        part = Part(
            tool_request=ToolRequest(
                name='write_file',
                input={'file_path': 'a.py', 'content': 'hi'},
            )
        )
        got = await PartConverter.to_gemini(part)
        assert isinstance(got, genai.types.Part)
        assert got.function_call is not None
        if got.function_call.id is not None:
            pytest.fail(f'function_call.id = {got.function_call.id!r}, want None')


class TestToolResponseToGemini:
    """Structured output is FunctionResponse.response; media is FunctionResponse.parts."""

    @pytest.mark.asyncio
    async def test_bare_output_is_one_function_response(self) -> None:
        part = Part(
            tool_response=ToolResponse(
                name='shot',
                ref='s1',
                output={'ok': True, 'label': 'lab'},
            )
        )
        got = await PartConverter.to_gemini(part)
        assert isinstance(got, genai.types.Part)
        assert got.function_response is not None
        if got.function_response.name != 'shot':
            pytest.fail(f'name = {got.function_response.name!r}, want shot')
        if got.function_response.id != 's1':
            pytest.fail(f'id = {got.function_response.id!r}, want s1')
        if got.function_response.response != {'name': 'shot', 'content': {'ok': True, 'label': 'lab'}}:
            pytest.fail(f'response = {got.function_response.response!r}')
        if got.function_response.parts:
            pytest.fail(f'parts = {got.function_response.parts!r}, want empty')
        if got.inline_data is not None:
            pytest.fail('bare output must not add inline_data')

    @pytest.mark.asyncio
    async def test_string_output_is_wrapped_as_dict(self) -> None:
        part = Part(tool_response=ToolResponse(name='weather', output='Sunny'))
        got = await PartConverter.to_gemini(part)
        assert isinstance(got, genai.types.Part)
        assert got.function_response is not None
        if got.function_response.response != {'name': 'weather', 'content': 'Sunny'}:
            pytest.fail(f'response = {got.function_response.response!r}')
        if got.function_response.parts:
            pytest.fail(f'parts = {got.function_response.parts!r}, want empty')

    @pytest.mark.asyncio
    async def test_content_media_is_function_response_parts(self) -> None:
        part = Part(
            tool_response=ToolResponse(
                name='shot',
                output={'ok': True, 'label': 'lab'},
                content=[{'media': {'contentType': 'image/png', 'url': 'data:image/png;base64,YWJj'}}],
            )
        )
        got = await PartConverter.to_gemini(part)
        assert isinstance(got, genai.types.Part)
        assert got.function_response is not None
        if got.function_response.response != {'name': 'shot', 'content': {'ok': True, 'label': 'lab'}}:
            pytest.fail(f'response = {got.function_response.response!r}')
        if got.inline_data is not None:
            pytest.fail('media must live on function_response.parts, not a sibling Part')
        fr_parts = got.function_response.parts or []
        if len(fr_parts) != 1:
            pytest.fail(f'parts = {len(fr_parts)}, want 1')
        blob = fr_parts[0].inline_data
        if blob is None:
            pytest.fail('function_response.parts[0] missing inline_data')
        if blob.mime_type != 'image/png':
            pytest.fail(f'mime_type = {blob.mime_type!r}, want image/png')
        if blob.data != b'abc':
            pytest.fail(f"data = {blob.data!r}, want b'abc'")

    @pytest.mark.asyncio
    async def test_output_none_with_part_objects_omits_content_key(self) -> None:
        """Multipart Part objects fold text/resource/inline-text into response['text'] and omit 'content'."""
        part = Part(
            tool_response=ToolResponse(
                name='files',
                ref='f1',
                output=None,
                content=[
                    Part.from_text('first line'),
                    Part.model_validate({'resource': {'uri': 'demo://resource/1'}}),
                    Part.from_media('data:text/plain;charset=utf-8;base64,aGVsbG8gd29ybGQ=', content_type='text/plain'),
                    Part.from_media('data:text/plain,percent%20encoded', content_type='text/plain'),
                    Part.from_media('data:application/gzip;base64,H4sI', content_type='application/gzip'),
                    Part.from_media('data:application/pdf;base64,JVBERi0=', content_type='application/pdf'),
                ],
            )
        )
        got = await PartConverter.to_gemini(part)
        assert isinstance(got, genai.types.Part)
        assert got.function_response is not None
        assert got.function_response.id == 'f1'
        assert got.function_response.response == {
            'name': 'files',
            'text': '\n'.join([
                'first line',
                'Resource: demo://resource/1',
                'hello world',
                'percent encoded',
                '[application/gzip content omitted: not supported by the model]',
            ]),
        }
        fr_parts = got.function_response.parts or []
        assert len(fr_parts) == 1
        assert fr_parts[0].inline_data is not None
        assert fr_parts[0].inline_data.mime_type == 'application/pdf'
        assert fr_parts[0].inline_data.data == b'%PDF-'

    @pytest.mark.asyncio
    async def test_wire_dicts_and_csv_media_and_gs_uri(self) -> None:
        """Runtime camelCase wire dicts work identically; text/csv and gs:// stay in FunctionResponse.parts."""
        part = Part(
            tool_response=ToolResponse(
                name='report',
                ref='r1',
                output=None,
                content=[
                    {'text': 'summary'},
                    {'resource': {'uri': 'demo://doc/2'}},
                    {'media': {'contentType': 'text/csv', 'url': 'data:text/csv;base64,YSxiCjEsMg=='}},
                    {'media': {'contentType': 'audio/wav', 'url': 'gs://bucket/clip.wav'}},
                ],
            )
        )
        got = await PartConverter.to_gemini(part)
        assert isinstance(got, genai.types.Part)
        assert got.function_response is not None
        assert got.function_response.response == {
            'name': 'report',
            'text': 'summary\nResource: demo://doc/2',
        }
        fr_parts = got.function_response.parts or []
        assert len(fr_parts) == 2
        assert fr_parts[0].inline_data is not None
        assert fr_parts[0].inline_data.mime_type == 'text/csv'
        assert fr_parts[0].inline_data.data == b'a,b\n1,2'
        assert fr_parts[1].file_data is not None
        assert fr_parts[1].file_data.file_uri == 'gs://bucket/clip.wav'
        assert fr_parts[1].file_data.mime_type == 'audio/wav'

    @pytest.mark.asyncio
    async def test_malformed_data_urls_and_invalid_items_degrade_to_text_notes(self) -> None:
        """Malformed data URLs and unparseable content items degrade to text without raising."""
        part = Part(
            tool_response=ToolResponse(
                name='messy',
                output=None,
                content=[
                    Part.from_media('data:image/png;base64,!!!not-valid-base64!!!', content_type='image/png'),
                    Part.from_media('data:text/plain;base64GARBAGE', content_type='text/plain'),
                    Part.from_media('data:;base64,!!!'),
                    Part.from_media('data:text/plain;base64,//8=', content_type='text/plain'),
                    {'unexpected': 42},
                ],
            )
        )
        got = await PartConverter.to_gemini(part)
        assert isinstance(got, genai.types.Part)
        assert got.function_response is not None
        assert not got.function_response.parts
        assert got.function_response.response == {
            'name': 'messy',
            'text': '\n'.join([
                '[image/png content omitted: not supported by the model]',
                '[text/plain content omitted: not supported by the model]',
                '[media content omitted: not supported by the model]',
                '\ufffd\ufffd',
                '{"unexpected": 42}',
            ]),
        }

    @pytest.mark.asyncio
    async def test_dict_output_with_content_key_preserved_when_text_only_tool_content_present(self) -> None:
        """Legacy output['content'] lifting must not mutate output when tool_response.content is non-empty."""
        original_output = {
            'status': 'ok',
            'content': [{'media': {'contentType': 'image/png', 'url': 'data:image/png;base64,YWJj'}}],
        }
        part = Part(
            tool_response=ToolResponse(
                name='inspect',
                output=original_output,
                content=[Part.from_text('extra note')],
            )
        )
        got = await PartConverter.to_gemini(part)
        assert isinstance(got, genai.types.Part)
        assert got.function_response is not None
        assert got.function_response.response == {
            'name': 'inspect',
            'content': original_output,
            'text': 'extra note',
        }
        assert not got.function_response.parts

    @pytest.mark.asyncio
    async def test_legacy_output_content_lifting_still_runs_when_tool_content_empty(self) -> None:
        """When tool_response.content is absent, legacy output['content'] media still lifts to parts."""
        part = Part(
            tool_response=ToolResponse(
                name='legacy_shot',
                output={
                    'status': 'ok',
                    'content': [
                        {'media': {'contentType': 'image/png; charset=binary', 'url': 'DATA:image/png;BASE64,YWJj'}}
                    ],
                },
            )
        )
        got = await PartConverter.to_gemini(part)
        assert isinstance(got, genai.types.Part)
        assert got.function_response is not None
        assert got.function_response.response == {'name': 'legacy_shot', 'content': {'status': 'ok'}}
        fr_parts = got.function_response.parts or []
        assert len(fr_parts) == 1
        assert fr_parts[0].inline_data is not None
        assert fr_parts[0].inline_data.mime_type == 'image/png'
        assert fr_parts[0].inline_data.data == b'abc'

    @pytest.mark.asyncio
    async def test_data_url_edge_cases_empty_base64_empty_mime_case_charset_and_params(self) -> None:
        """Covers empty base64, empty MIME, uppercase DATA:, charset=latin-1, and parameterized contentType."""
        part = Part(
            tool_response=ToolResponse(
                name='edges',
                output=None,
                content=[
                    Part.from_media('data:image/png;base64,', content_type='image/png'),
                    Part.from_media('data:,hello%20world'),
                    Part.from_media('data:;charset=utf-8,caf%C3%A9'),
                    Part.from_media('data:charset=utf-8,bare-param'),
                    Part.from_media('data:text/plain;charset=latin-1,caf%E9', content_type='text/plain'),
                    Part.from_media('data:text/plain;charset=no-such-encoding,fallback', content_type='text/plain'),
                    Part.from_media('data:text/plain;charset=idna,idna-fallback', content_type='text/plain'),
                    Part.from_media('data:text/plain;base64,', content_type='text/plain'),
                    Part.from_media('data:;base64,YWJj'),
                    Part.from_media('DATA:image/png;BASE64,YWJj'),
                    Part.from_media('data:text/csv;base64,YSxi', content_type='text/csv; charset=utf-8'),
                ],
            )
        )
        got = await PartConverter.to_gemini(part)
        assert isinstance(got, genai.types.Part)
        assert got.function_response is not None
        assert got.function_response.response == {
            'name': 'edges',
            'text': '\n'.join([
                '[image/png content omitted: not supported by the model]',
                'hello world',
                'café',
                'bare-param',
                'café',
                'fallback',
                'idna-fallback',
                '',
                '[media content omitted: not supported by the model]',
            ]),
        }
        fr_parts = got.function_response.parts or []
        assert len(fr_parts) == 2
        assert fr_parts[0].inline_data is not None
        assert fr_parts[0].inline_data.mime_type == 'image/png'
        assert fr_parts[0].inline_data.data == b'abc'
        assert fr_parts[1].inline_data is not None
        assert fr_parts[1].inline_data.mime_type == 'text/csv'
        assert fr_parts[1].inline_data.data == b'a,b'

    @pytest.mark.asyncio
    async def test_remote_http_tool_media_normalizes_and_checks_downloaded_content_type(self) -> None:
        """Remote HTTP media in tool_response.content normalizes Content-Type and degrades unsupported types."""
        part = Part(
            tool_response=ToolResponse(
                name='fetch',
                output=None,
                content=[
                    Part.from_media('https://example.com/asset/1'),
                    Part.from_media('https://example.com/asset/2'),
                ],
            )
        )
        with patch.object(
            PartConverter,
            '_download_image',
            new_callable=AsyncMock,
            side_effect=[
                (b'pngbytes', 'Image/PNG; charset=binary'),
                (b'gzbytes', 'application/gzip; charset=binary'),
            ],
        ):
            got = await PartConverter.to_gemini(part)
        assert isinstance(got, genai.types.Part)
        assert got.function_response is not None
        assert got.function_response.response == {
            'name': 'fetch',
            'text': '[media content omitted: not supported by the model]',
        }
        fr_parts = got.function_response.parts or []
        assert len(fr_parts) == 1
        assert fr_parts[0].inline_data is not None
        assert fr_parts[0].inline_data.mime_type == 'image/png'
        assert fr_parts[0].inline_data.data == b'pngbytes'

    @pytest.mark.asyncio
    async def test_remote_http_tool_media_download_failure_degrades_to_note(self) -> None:
        """An HTTP download failure on tool_response.content media degrades to an omission note."""
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(404)))
        part = Part(
            tool_response=ToolResponse(
                name='fetch',
                output=None,
                content=[
                    Part.from_media('https://cdn.example.com/missing.jpg', content_type='image/jpeg'),
                ],
            )
        )
        with patch('genkit_google_genai._models._utils._media_client', return_value=client):
            got = await PartConverter.to_gemini(part)
        assert isinstance(got, genai.types.Part)
        assert got.function_response is not None
        assert not got.function_response.parts
        assert got.function_response.response == {
            'name': 'fetch',
            'text': '[image/jpeg content omitted: not supported by the model]',
        }


class TestToolResponseFromGemini:
    """Inbound peels the dict wrap and keeps FunctionResponse.parts on the same tool."""

    def test_unwraps_name_content_envelope(self) -> None:
        part = genai.types.Part(
            function_response=genai.types.FunctionResponse(
                name='shot',
                id='s1',
                response={'name': 'shot', 'content': {'ok': True, 'label': 'lab'}},
            )
        )
        got = PartConverter.from_gemini(part)
        assert got.tool_response is not None
        tr = got.tool_response
        if tr.name != 'shot':
            pytest.fail(f'name = {tr.name!r}, want shot')
        if tr.ref != 's1':
            pytest.fail(f'ref = {tr.ref!r}, want s1')
        if tr.output != {'ok': True, 'label': 'lab'}:
            pytest.fail(f'output = {tr.output!r}')
        if tr.content is not None:
            pytest.fail(f'content = {tr.content!r}, want None')

    def test_unwraps_string_content(self) -> None:
        part = genai.types.Part(
            function_response=genai.types.FunctionResponse(
                name='weather',
                response={'name': 'weather', 'content': 'Sunny'},
            )
        )
        got = PartConverter.from_gemini(part)
        assert got.tool_response is not None
        if got.tool_response.output != 'Sunny':
            pytest.fail(f'output = {got.tool_response.output!r}, want Sunny')

    @pytest.mark.asyncio
    async def test_round_trip_keeps_output_and_media_together(self) -> None:
        part = Part(
            tool_response=ToolResponse(
                name='shot',
                ref='s1',
                output={'ok': True, 'label': 'lab'},
                content=[{'media': {'contentType': 'image/png', 'url': 'data:image/png;base64,YWJj'}}],
            )
        )
        outbound = await PartConverter.to_gemini(part)
        assert isinstance(outbound, genai.types.Part)
        got = PartConverter.from_gemini(outbound)
        assert got.tool_response is not None
        tr = got.tool_response
        if tr.output != {'ok': True, 'label': 'lab'}:
            pytest.fail(f'output = {tr.output!r}')
        if tr.content != [{'media': {'url': 'data:image/png;base64,YWJj', 'contentType': 'image/png'}}]:
            pytest.fail(f'content = {tr.content!r}')

    def test_unwraps_name_only_envelope(self) -> None:
        part = genai.types.Part(
            function_response=genai.types.FunctionResponse(
                name='shot',
                response={'name': 'shot'},
                parts=[genai.types.FunctionResponsePart.from_bytes(data=b'abc', mime_type='image/png')],
            )
        )
        got = PartConverter.from_gemini(part)
        assert got.tool_response is not None
        assert got.tool_response.output is None
        assert got.tool_response.content == [
            {'media': {'url': 'data:image/png;base64,YWJj', 'contentType': 'image/png'}}
        ]

    def test_unwraps_name_and_text_envelope(self) -> None:
        part = genai.types.Part(
            function_response=genai.types.FunctionResponse(
                name='notes',
                response={'name': 'notes', 'text': 'hello\nworld'},
            )
        )
        got = PartConverter.from_gemini(part)
        assert got.tool_response is not None
        assert got.tool_response.output is None
        assert got.tool_response.content == [{'text': 'hello\nworld'}]

    def test_unwraps_name_content_and_text_envelope_losslessly(self) -> None:
        part = genai.types.Part(
            function_response=genai.types.FunctionResponse(
                name='shot',
                id='s2',
                response={'name': 'shot', 'content': {'ok': True}, 'text': 'captured'},
                parts=[genai.types.FunctionResponsePart.from_bytes(data=b'abc', mime_type='image/png')],
            )
        )
        got = PartConverter.from_gemini(part)
        assert got.tool_response is not None
        assert got.tool_response.output == {'ok': True}
        assert got.tool_response.content == [
            {'text': 'captured'},
            {'media': {'url': 'data:image/png;base64,YWJj', 'contentType': 'image/png'}},
        ]

    def test_leaves_non_envelope_dict_untouched(self) -> None:
        part = genai.types.Part(
            function_response=genai.types.FunctionResponse(
                name='shot',
                response={'name': 'shot', 'extra': 123},
            )
        )
        got = PartConverter.from_gemini(part)
        assert got.tool_response is not None
        assert got.tool_response.output == {'name': 'shot', 'extra': 123}
        assert got.tool_response.content is None

    def test_preserves_empty_response_dict_when_name_is_none(self) -> None:
        """An empty dict response with name=None must not be mistaken for our envelope."""
        part = genai.types.Part(
            function_response=genai.types.FunctionResponse(
                name=None,
                response={},
            )
        )
        got = PartConverter.from_gemini(part)
        assert got.tool_response is not None
        assert got.tool_response.output == {}
        assert got.tool_response.content is None

    @pytest.mark.asyncio
    async def test_round_trip_output_none_with_text_and_media(self) -> None:
        part = Part(
            tool_response=ToolResponse(
                name='shot',
                ref='s3',
                output=None,
                content=[
                    Part.from_text('caption'),
                    Part.from_media('data:image/png;base64,YWJj', content_type='image/png'),
                ],
            )
        )
        outbound = await PartConverter.to_gemini(part)
        assert isinstance(outbound, genai.types.Part)
        got = PartConverter.from_gemini(outbound)
        assert got.tool_response is not None
        assert got.tool_response.output is None
        assert got.tool_response.content == [
            {'text': 'caption'},
            {'media': {'url': 'data:image/png;base64,YWJj', 'contentType': 'image/png'}},
        ]


class TestDownloadMediaErrors:
    """A bad media URL is the caller's problem; host outages stay retryable."""

    @staticmethod
    def _client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    @pytest.mark.asyncio
    @pytest.mark.parametrize('code', [403, 404, 410])
    async def test_client_error_is_invalid_argument(self, code: int) -> None:
        """A 404 must not be NOT_FOUND: fallback would try another model on the same dead URL."""
        client = self._client(lambda request: httpx.Response(code))
        part = Part.from_media('https://cdn.example.com/menu/tartine.jpg', content_type='image/jpeg')

        with patch('genkit_google_genai._models._utils._media_client', return_value=client):
            with pytest.raises(GenkitError) as raised:
                await PartConverter.to_gemini(part)

        assert raised.value.status == 'INVALID_ARGUMENT'
        assert isinstance(raised.value.__cause__, httpx.HTTPStatusError)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'code',
        [408, 429, 500, 503],
    )
    async def test_transient_status_stays_raw(self, code: int) -> None:
        """A media host's 408, 429, or 5xx is not Gemini's failure, so Fallback must not switch models over it."""
        client = self._client(lambda request: httpx.Response(code, headers={'Retry-After': '4'}))
        part = Part.from_media('https://cdn.example.com/menu/tartine.jpg', content_type='image/jpeg')

        with patch('genkit_google_genai._models._utils._media_client', return_value=client):
            with pytest.raises(httpx.HTTPStatusError) as raised:
                await PartConverter.to_gemini(part)

        assert raised.value.response.status_code == code

    @pytest.mark.asyncio
    async def test_connect_error_stays_raw(self) -> None:
        def refuse(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError('connection refused', request=request)

        client = self._client(refuse)
        part = Part.from_media('https://cdn.example.com/menu/tartine.jpg', content_type='image/jpeg')

        with patch('genkit_google_genai._models._utils._media_client', return_value=client):
            with pytest.raises(httpx.ConnectError):
                await PartConverter.to_gemini(part)


class TestThoughtSignatureDecoding:
    """Signatures decode from standard or URL-safe base64; a bad one is dropped, not fatal."""

    @pytest.mark.asyncio
    async def test_malformed_thought_signature_is_dropped_not_fatal(self) -> None:
        part = Part.from_text('hello', metadata={'thoughtSignature': '%%%not-valid-base64!'})

        back = await PartConverter.to_gemini(part)

        assert not isinstance(back, list)
        assert back.text == 'hello'
        assert back.thought_signature is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'part',
        [
            Part.from_text('hello', metadata={'thoughtSignature': 'skip_thought_signature_validator'}),
            Part.from_tool_request(
                'lookup_menu', {}, metadata={'thoughtSignature': 'skip_thought_signature_validator'}
            ),
        ],
        ids=['text', 'tool_request'],
    )
    async def test_skip_validator_placeholder_round_trips(self, part: Part) -> None:
        """Gemini's documented placeholder is URL-safe base64 and reaches the wire unchanged."""
        back = await PartConverter.to_gemini(part)

        assert not isinstance(back, list)
        assert back.thought_signature is not None
        assert (
            back.model_dump(mode='json', exclude_none=True)['thought_signature'] == 'skip_thought_signature_validator'
        )

    @pytest.mark.asyncio
    async def test_sdk_json_dump_signature_decodes(self) -> None:
        """google-genai writes URL-safe base64 when it dumps a Part to JSON; that string decodes back."""
        sig = bytes([0xFB, 0xFF, 0xBF, 0x00])
        dumped = genai.types.Part(text='hi', thought_signature=sig).model_dump(mode='json')['thought_signature']
        assert '-' in dumped or '_' in dumped

        back = await PartConverter.to_gemini(Part.from_text('hi', metadata={'thoughtSignature': dumped}))

        assert not isinstance(back, list)
        assert back.thought_signature == sig

    @pytest.mark.asyncio
    async def test_unpadded_signature_decodes(self) -> None:
        back = await PartConverter.to_gemini(Part.from_text('hi', metadata={'thoughtSignature': 'c2lnbg'}))

        assert not isinstance(back, list)
        assert back.thought_signature == b'sign'


@pytest.mark.asyncio
async def test_tool_response_malformed_and_whitespace_urls_degrade_to_notes() -> None:
    """Malformed URLs (urlsplit ValueError) and whitespace-only URLs degrade to omission notes."""
    part = Part(
        tool_response=ToolResponse(
            name='inspect',
            output={'ok': True},
            content=[
                Part.from_media('http://[::1/bad.png'),
                Part.from_media('   ', content_type='image/png'),
            ],
        )
    )
    converted = await PartConverter.to_gemini(part)
    assert not isinstance(converted, list)
    fr = converted.function_response
    assert fr is not None
    assert not fr.parts
    assert fr.response is not None
    assert 'text' in fr.response
    assert '[media content omitted:' in fr.response['text']
    assert '[image/png content omitted:' in fr.response['text']
