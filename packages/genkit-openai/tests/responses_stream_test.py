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

"""Streaming Responses API calls through the real OpenAI SDK against canned SSE bodies."""

import base64
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import MagicMock, PropertyMock

import httpx
import pytest
from genkit_openai._models._responses import OpenAIResponsesModel
from openai import AsyncOpenAI

from genkit import FinishReason, GenkitError, Message, ModelResponse, ModelResponseChunk, Part, Role
from genkit.model import ModelContext, ModelRequest, ToolDefinition

_PNG = base64.b64encode(b'\x89PNG\r\n\x1a\n' + b'\x00' * 16).decode()


def _sse(*events: dict[str, Any]) -> str:
    return ''.join(f'event: {e["type"]}\ndata: {json.dumps(e)}\n\n' for e in events)


def _response(status: str = 'completed', output: list[dict[str, Any]] | None = None, **extra: Any) -> dict[str, Any]:
    return {
        'id': 'resp_1',
        'object': 'response',
        'created_at': 0,
        'model': 'gpt-5.5-pro',
        'status': status,
        'output': output or [],
        **extra,
    }


def _text_item(text: str) -> dict[str, Any]:
    return {
        'type': 'message',
        'id': 'msg_1',
        'role': 'assistant',
        'status': 'completed',
        'content': [{'type': 'output_text', 'text': text, 'annotations': []}],
    }


def _request(**kwargs: Any) -> ModelRequest:
    return ModelRequest(messages=[Message(role=Role.USER, content=[Part.from_text('hi')])], config={}, **kwargs)


class _Ctx:
    def __init__(self) -> None:
        self.chunks: list[ModelResponseChunk] = []
        self.ctx = MagicMock(spec=ModelContext)
        type(self.ctx).is_streaming = PropertyMock(return_value=True)
        self.ctx.send_chunk.side_effect = self.chunks.append


async def _stream(
    body: str | httpx.AsyncByteStream, request: ModelRequest | None = None, ctx: _Ctx | None = None
) -> tuple[ModelResponse, list[ModelResponseChunk], list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(json.loads(req.content))
        headers = {'content-type': 'text/event-stream'}
        if isinstance(body, str):
            return httpx.Response(200, headers=headers, content=body.encode())
        return httpx.Response(200, headers=headers, stream=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = AsyncOpenAI(api_key='test-key', http_client=http_client, max_retries=0)
        ctx = ctx or _Ctx()
        response = await OpenAIResponsesModel('gpt-5.5-pro', client).generate(request or _request(), ctx.ctx)
    return response, ctx.chunks, sent


@pytest.mark.asyncio
async def test_text_and_reasoning_deltas_stream_as_chunks() -> None:
    """Text and reasoning summary deltas arrive as chunks; the final message comes from the completed response."""
    final = _response(
        output=[
            {'type': 'reasoning', 'id': 'rs_1', 'summary': [{'type': 'summary_text', 'text': 'Think.'}]},
            _text_item('Hello there'),
        ]
    )
    body = _sse(
        {'type': 'response.created', 'sequence_number': 0, 'response': _response('in_progress')},
        {
            'type': 'response.reasoning_summary_text.delta',
            'sequence_number': 1,
            'item_id': 'rs_1',
            'output_index': 0,
            'summary_index': 0,
            'delta': 'Think.',
        },
        {
            'type': 'response.output_text.delta',
            'sequence_number': 2,
            'item_id': 'msg_1',
            'output_index': 1,
            'content_index': 0,
            'delta': 'Hello ',
            'logprobs': [],
        },
        {
            'type': 'response.output_text.delta',
            'sequence_number': 3,
            'item_id': 'msg_1',
            'output_index': 1,
            'content_index': 0,
            'delta': 'there',
            'logprobs': [],
        },
        {'type': 'response.completed', 'sequence_number': 4, 'response': final},
    )

    response, chunks, sent = await _stream(body)

    assert sent[0]['stream'] is True
    assert [c.content[0].reasoning for c in chunks[:1]] == ['Think.']
    assert [c.text for c in chunks[1:]] == ['Hello ', 'there']
    assert response.text == 'Hello there'
    assert response.message is not None
    assert response.message.content[0].metadata == {'itemId': 'rs_1'}
    assert response.finish_reason == FinishReason.STOP


def _function_call_events(name: str, fragments: list[str]) -> list[dict[str, Any]]:
    item = {'type': 'function_call', 'id': 'fc_1', 'call_id': 'call_1', 'name': name, 'arguments': ''}
    events: list[dict[str, Any]] = [
        {'type': 'response.output_item.added', 'sequence_number': 1, 'output_index': 0, 'item': item}
    ]
    events.extend(
        {
            'type': 'response.function_call_arguments.delta',
            'sequence_number': 2 + i,
            'item_id': 'fc_1',
            'output_index': 0,
            'delta': fragment,
        }
        for i, fragment in enumerate(fragments)
    )
    done = {**item, 'arguments': ''.join(fragments), 'status': 'completed'}
    events.append({'type': 'response.completed', 'sequence_number': 99, 'response': _response(output=[done])})
    return events


@pytest.mark.asyncio
async def test_function_call_arguments_stream_as_fragments() -> None:
    """Each arguments delta is a tool request chunk carrying the fragment; the final input is parsed."""
    request = _request(
        tools=[
            ToolDefinition(name='order', description='', input_schema={'type': 'object', 'properties': {'dish': {}}})
        ]
    )

    response, chunks, _ = await _stream(_sse(*_function_call_events('order', ['{"dish"', ': "soup"}'])), request)

    fragments = [c.content[0].tool_request for c in chunks]
    assert [f.input for f in fragments if f] == ['{"dish"', ': "soup"}']
    assert all(f is not None and f.ref == 'call_1' and f.name == 'order' for f in fragments)
    assert response.message is not None
    tool_request = response.message.content[0].tool_request
    assert tool_request is not None
    assert tool_request.input == {'dish': 'soup'}


@pytest.mark.asyncio
async def test_wrapped_tool_fragments_are_held_and_sent_unwrapped() -> None:
    """A scalar-input tool's fragments are held and sent once, unwrapped, at the end."""
    request = _request(tools=[ToolDefinition(name='city', description='', input_schema={'type': 'string'})])

    response, chunks, _ = await _stream(_sse(*_function_call_events('city', ['{"input"', ': "Rome"}'])), request)

    assert len(chunks) == 1
    held = chunks[0].content[0].tool_request
    assert held is not None
    assert held.input == '"Rome"'
    assert response.message is not None
    assert response.message.content[0].tool_request is not None
    assert response.message.content[0].tool_request.input == 'Rome'


@pytest.mark.asyncio
async def test_incomplete_terminal_reports_length() -> None:
    """A response.incomplete terminal for the token cap finishes with LENGTH."""
    body = _sse({
        'type': 'response.incomplete',
        'sequence_number': 1,
        'response': _response(
            'incomplete', output=[_text_item('Partial')], incomplete_details={'reason': 'max_output_tokens'}
        ),
    })

    response, _, _ = await _stream(body)

    assert response.finish_reason == FinishReason.LENGTH
    assert response.text == 'Partial'


@pytest.mark.asyncio
async def test_failed_terminal_raises_with_mapped_status() -> None:
    """A response.failed terminal raises a GenkitError with the status of its error code."""
    body = _sse({
        'type': 'response.failed',
        'sequence_number': 1,
        'response': _response('failed', error={'code': 'server_error', 'message': 'Boom'}),
    })

    with pytest.raises(GenkitError) as raised:
        await _stream(body)

    assert raised.value.status == 'INTERNAL'
    assert 'Boom' in str(raised.value)


@pytest.mark.asyncio
async def test_error_event_raises_with_mapped_status() -> None:
    """An `error` event raises with the status its code maps to."""
    body = _sse({
        'type': 'error',
        'sequence_number': 1,
        'code': 'rate_limit_exceeded',
        'message': 'Too many requests',
        'param': None,
    })

    with pytest.raises(GenkitError) as raised:
        await _stream(body)

    assert raised.value.status == 'RESOURCE_EXHAUSTED'
    assert 'Too many requests' in str(raised.value)


@pytest.mark.asyncio
async def test_stream_without_terminal_event_is_internal() -> None:
    """A stream that ends before a terminal event raises INTERNAL."""
    body = _sse({'type': 'response.created', 'sequence_number': 0, 'response': _response('in_progress')})

    with pytest.raises(GenkitError) as raised:
        await _stream(body)

    assert raised.value.status == 'INTERNAL'


class _DroppingStream(httpx.AsyncByteStream):
    def __init__(self, first: bytes) -> None:
        self._first = first

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._first
        raise httpx.RemoteProtocolError('peer closed connection')


@pytest.mark.asyncio
async def test_dropped_connection_is_unavailable() -> None:
    """A connection that drops mid-stream raises UNAVAILABLE."""
    first = _sse({'type': 'response.created', 'sequence_number': 0, 'response': _response('in_progress')}).encode()

    with pytest.raises(GenkitError) as raised:
        await _stream(_DroppingStream(first))

    assert raised.value.status == 'UNAVAILABLE'


@pytest.mark.asyncio
async def test_generated_image_streams_as_media_chunk() -> None:
    """A finished image_generation_call item is sent as a media chunk."""
    item = {'type': 'image_generation_call', 'id': 'ig_1', 'status': 'completed', 'result': _PNG}
    body = _sse(
        {'type': 'response.output_item.done', 'sequence_number': 1, 'output_index': 0, 'item': item},
        {'type': 'response.completed', 'sequence_number': 2, 'response': _response(output=[item])},
    )

    response, chunks, _ = await _stream(body)

    [chunk] = chunks
    assert chunk.content[0].media is not None
    assert chunk.content[0].media.content_type == 'image/png'
    assert response.message is not None
    assert response.message.content[0].media is not None


@pytest.mark.asyncio
async def test_wrapped_tool_arguments_from_item_done_when_no_deltas() -> None:
    """With no argument deltas, a held scalar-input call takes its arguments from output_item.done."""
    request = _request(tools=[ToolDefinition(name='city', description='', input_schema={'type': 'string'})])
    item = {'type': 'function_call', 'id': 'fc_1', 'call_id': 'call_1', 'name': 'city', 'arguments': ''}
    done = {**item, 'arguments': '{"input": "Rome"}', 'status': 'completed'}
    body = _sse(
        {'type': 'response.output_item.added', 'sequence_number': 1, 'output_index': 0, 'item': item},
        {'type': 'response.output_item.done', 'sequence_number': 2, 'output_index': 0, 'item': done},
        {'type': 'response.completed', 'sequence_number': 3, 'response': _response(output=[done])},
    )

    _, chunks, _ = await _stream(body, request)

    [chunk] = chunks
    assert chunk.content[0].tool_request is not None
    assert chunk.content[0].tool_request.input == '"Rome"'


@pytest.mark.asyncio
async def test_tool_arguments_from_item_done_stream_when_no_deltas() -> None:
    """With no argument deltas, a tool call sends one chunk with the arguments from output_item.done."""
    item = {'type': 'function_call', 'id': 'fc_1', 'call_id': 'call_1', 'name': 'order', 'arguments': ''}
    done = {**item, 'arguments': '{"dish": "soup"}', 'status': 'completed'}
    body = _sse(
        {'type': 'response.output_item.added', 'sequence_number': 1, 'output_index': 0, 'item': item},
        {'type': 'response.output_item.done', 'sequence_number': 2, 'output_index': 0, 'item': done},
        {'type': 'response.completed', 'sequence_number': 3, 'response': _response(output=[done])},
    )

    _, chunks, _ = await _stream(body)

    [chunk] = chunks
    assert chunk.content[0].tool_request is not None
    assert chunk.content[0].tool_request.input == '{"dish": "soup"}'
    assert chunk.content[0].tool_request.ref == 'call_1'


@pytest.mark.asyncio
async def test_failed_terminal_sends_no_held_tool_chunk() -> None:
    """A failed response raises without first sending a held scalar-input tool call."""
    request = _request(tools=[ToolDefinition(name='city', description='', input_schema={'type': 'string'})])
    events = _function_call_events('city', ['{"input": "Rome"}'])
    events[-1] = {
        'type': 'response.failed',
        'sequence_number': 99,
        'response': _response('failed', error={'code': 'server_error', 'message': 'Boom'}),
    }
    ctx = _Ctx()

    with pytest.raises(GenkitError):
        await _stream(_sse(*events), request, ctx)

    assert ctx.chunks == []


class _ClosingStream(httpx.AsyncByteStream):
    def __init__(self, body: bytes) -> None:
        self._body = body
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._body

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_error_event_closes_the_stream() -> None:
    """An error event closes the HTTP stream before the error propagates."""
    body = _ClosingStream(
        _sse({'type': 'error', 'sequence_number': 1, 'code': 'server_error', 'message': 'Boom', 'param': None}).encode()
    )

    with pytest.raises(GenkitError):
        await _stream(body)

    assert body.closed
