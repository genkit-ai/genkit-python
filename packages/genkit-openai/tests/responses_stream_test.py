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

"""Streaming over the Responses API."""

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from genkit_openai import OpenAI
from pydantic import BaseModel
from responses_fakes import ResponsesServer, function_call, message, reasoning, response, sse

from genkit import FinishReason, Genkit, ModelResponse, ModelResponseChunk

MODEL = OpenAI.responses_model('gpt-5-nano')


def _delta(event_type: str, delta: str, output_index: int = 0) -> dict[str, Any]:
    return {'type': event_type, 'delta': delta, 'output_index': output_index, 'item_id': 'x', 'content_index': 0}


def _completed(final: dict[str, Any], event_type: str = 'response.completed') -> dict[str, Any]:
    return {'type': event_type, 'response': final}


async def _stream(ai: Genkit, **kwargs: Any) -> tuple[list[ModelResponseChunk], ModelResponse]:  # noqa: ANN401
    result = ai.generate_stream(model=MODEL, prompt='hi', **kwargs)
    chunks = [chunk async for chunk in result.stream]
    return chunks, await result.response


def _with_tool(server: ResponsesServer) -> Genkit:
    ai = server.genkit()

    @ai.tool()
    async def lookup_menu(dish: str) -> str:
        """Look up a dish."""
        return f'{dish}: in stock'

    return ai


@pytest.mark.asyncio
async def test_text_and_reasoning_deltas_stream_and_final_matches_non_streaming() -> None:
    """Deltas arrive as chunks; the final message is the non-streaming mapping of the terminal response."""
    final = response([reasoning('Thinking.'), message('Pho is in stock.')])
    events = [
        _delta('response.reasoning_summary_text.delta', 'Thinking.'),
        _delta('response.output_text.delta', 'Pho is ', 1),
        _delta('response.output_text.delta', 'in stock.', 1),
        {'type': 'response.output_text.annotation.added', 'annotation': {}, 'output_index': 1},
        {'type': 'response.some_future_event'},
        _completed(final),
    ]
    server = ResponsesServer(sse(events), final)
    ai = server.genkit()

    chunks, streamed = await _stream(ai)
    plain = await ai.generate(model=MODEL, prompt='hi')

    assert [(c.content[0].reasoning, c.content[0].text) for c in chunks] == [
        ('Thinking.', None),
        (None, 'Pho is '),
        (None, 'in stock.'),
    ]
    assert server.bodies[0]['stream'] is True
    assert streamed.message == plain.message
    assert streamed.finish_reason == FinishReason.STOP


@pytest.mark.asyncio
async def test_tool_argument_fragments_stream_as_tool_requests() -> None:
    """Each argument delta is a tool request chunk; a scalar-input tool is held and sent unwrapped at the end."""
    call = function_call('lookup_menu', {'input': 'pho'})
    events = [
        {'type': 'response.output_item.added', 'output_index': 0, 'item': {**call, 'arguments': ''}},
        _delta('response.function_call_arguments.delta', '{"input": '),
        _delta('response.function_call_arguments.delta', '"pho"}'),
        _completed(response([call])),
    ]
    server = ResponsesServer(sse(events), response([message('In stock.')]))
    ai = _with_tool(server)

    chunks, final = await _stream(ai, tools=['lookup_menu'], max_turns=1, return_tool_requests=True)

    requests = [p.tool_request for c in chunks for p in c.content if p.tool_request is not None]
    assert [(r.ref, r.name, r.input) for r in requests] == [('call_1', 'lookup_menu', '"pho"')]
    assert final.message is not None
    assert final.message.content[0].tool_request is not None
    assert final.message.content[0].tool_request.input == 'pho'


@pytest.mark.asyncio
async def test_wrapped_output_schema_is_unwrapped_in_chunks() -> None:
    """A scalar-root reply streams as the bare value."""
    final = response([message('{"value": 42}')])
    events = [
        _delta('response.output_text.delta', '{"value": '),
        _delta('response.output_text.delta', '42}'),
        _completed(final),
    ]
    server = ResponsesServer(sse(events))

    chunks, result = await _stream(server.genkit(), output_schema=int)

    assert ''.join(c.text for c in chunks) == '42'
    assert result.output == 42


@pytest.mark.asyncio
async def test_incomplete_terminal_maps_length() -> None:
    """response.incomplete for the token cap is LENGTH."""
    final = response([message('Pho')], status='incomplete', incomplete_details={'reason': 'max_output_tokens'})
    server = ResponsesServer(
        sse([_delta('response.output_text.delta', 'Pho'), _completed(final, 'response.incomplete')])
    )

    _, result = await _stream(server.genkit())

    assert result.finish_reason == FinishReason.LENGTH


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('events', 'status'),
    [
        (
            [
                _completed(
                    response([], status='failed', error={'code': 'server_error', 'message': 'boom'}), 'response.failed'
                )
            ],
            'INTERNAL',
        ),
        ([{'type': 'error', 'code': 'rate_limit_exceeded', 'message': 'boom', 'param': None}], 'RESOURCE_EXHAUSTED'),
        ([_delta('response.output_text.delta', 'Pho')], 'UNAVAILABLE'),
    ],
)
async def test_failed_error_and_truncated_streams_raise(events: list[dict[str, Any]], status: str) -> None:
    """A failed terminal, an error event, or a stream with no terminal event is an error."""
    server = ResponsesServer(sse(events))

    _, result = await _stream(server.genkit())

    assert result.finish_reason == FinishReason.FAILED
    assert result.error is not None
    assert result.error.status == status


@pytest.mark.asyncio
async def test_non_streaming_model_sends_one_chunk() -> None:
    """o3-pro rejects stream=True, so it is called once and the reply is one chunk."""
    server = ResponsesServer(response([message('Pho.')]))
    ai = server.genkit()

    result = ai.generate_stream(model='openai/o3-pro', prompt='hi')
    chunks = [chunk async for chunk in result.stream]
    await result.response

    assert 'stream' not in server.bodies[0]
    assert [c.text for c in chunks] == ['Pho.']


class _TrackedStream(httpx.AsyncByteStream):
    def __init__(self, body: str) -> None:
        self.body = body.encode()
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.body

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_an_error_event_closes_the_http_stream() -> None:
    """Raising on an in-band error closes the HTTP stream at once instead of leaving it to the garbage collector."""
    body = _TrackedStream(
        sse([
            {'type': 'error', 'code': 'server_error', 'message': 'boom', 'param': None},
            _delta('response.output_text.delta', 'late'),
        ])
    )
    server = ResponsesServer()

    def handler(request: httpx.Request) -> httpx.Response:
        server.requests.append((request.url.path, {}))
        return httpx.Response(200, stream=body, headers={'content-type': 'text/event-stream'})

    server.handler = handler  # type: ignore[method-assign]

    _, result = await _stream(server.genkit())

    assert result.error is not None
    assert body.closed


def _with_object_tool(server: ResponsesServer) -> Genkit:
    ai = server.genkit()

    class Order(BaseModel):
        dish: str

    @ai.tool()
    async def place_order(order: Order) -> str:
        """Place an order."""
        return 'ok'

    return ai


@pytest.mark.asyncio
async def test_a_failed_stream_sends_no_held_tool_request() -> None:
    """A held scalar-input tool request is not sent when the stream ends in failure."""
    call = function_call('lookup_menu', {'input': 'pho'})
    failed = response([call], status='failed', error={'code': 'server_error', 'message': 'boom'})
    events = [
        {'type': 'response.output_item.added', 'output_index': 0, 'item': {**call, 'arguments': ''}},
        _delta('response.function_call_arguments.delta', '{"input": "pho"}'),
        _completed(failed, 'response.failed'),
    ]
    server = ResponsesServer(sse(events))

    chunks, result = await _stream(_with_tool(server), tools=['lookup_menu'], max_turns=1, return_tool_requests=True)

    assert result.error is not None
    assert [p for c in chunks for p in c.content if p.tool_request is not None] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('tool', 'arguments', 'streamed_input'),
    [
        ('lookup_menu', {'input': 'pho'}, '"pho"'),
        ('place_order', {'dish': 'pho'}, '{"dish": "pho"}'),
    ],
)
async def test_arguments_sent_only_when_the_call_is_done_still_stream(
    tool: str, arguments: dict[str, Any], streamed_input: str
) -> None:
    """A function call whose arguments arrive only on output_item.done still streams one tool request."""
    call = function_call(tool, arguments)
    events = [
        {'type': 'response.output_item.added', 'output_index': 0, 'item': {**call, 'arguments': ''}},
        {'type': 'response.output_item.done', 'output_index': 0, 'item': call},
        _completed(response([call])),
    ]
    server = ResponsesServer(sse(events))
    ai = _with_object_tool(server)

    @ai.tool()
    async def lookup_menu(dish: str) -> str:
        """Look up a dish."""
        return f'{dish}: in stock'

    chunks, _ = await _stream(ai, tools=[tool], max_turns=1, return_tool_requests=True)

    requests = [p.tool_request for c in chunks for p in c.content if p.tool_request is not None]
    assert [(r.ref, r.name, r.input) for r in requests] == [('call_1', tool, streamed_input)]


@pytest.mark.asyncio
async def test_fragments_of_two_calls_go_to_the_call_at_their_output_index() -> None:
    """Interleaved fragments stream under their own call; a held scalar-input call is sent after the terminal event."""
    thinking = reasoning('Choosing the dishes.')
    order = function_call('place_order', {'dish': 'pho'}, call_id='call_1', item_id='fc_1')
    lookup = function_call('lookup_menu', {'input': 'laksa'}, call_id='call_2', item_id='fc_2')
    events = [
        {'type': 'response.output_item.added', 'output_index': 0, 'item': {**thinking, 'summary': []}},
        {'type': 'response.output_item.done', 'output_index': 0, 'item': thinking},
        {'type': 'response.output_item.added', 'output_index': 1, 'item': {**order, 'arguments': ''}},
        {'type': 'response.output_item.added', 'output_index': 2, 'item': {**lookup, 'arguments': ''}},
        _delta('response.function_call_arguments.delta', '{"dish": ', 1),
        _delta('response.function_call_arguments.delta', '{"input": "laksa"}', 2),
        _delta('response.function_call_arguments.delta', '"pho"}', 1),
        {'type': 'response.output_item.done', 'output_index': 1, 'item': order},
        {'type': 'response.output_item.done', 'output_index': 2, 'item': lookup},
        _completed(response([thinking, order, lookup])),
    ]
    server = ResponsesServer(sse(events))
    ai = _with_object_tool(server)

    @ai.tool()
    async def lookup_menu(dish: str) -> str:
        """Look up a dish."""
        return f'{dish}: in stock'

    chunks, final = await _stream(ai, tools=['place_order', 'lookup_menu'], max_turns=1, return_tool_requests=True)

    requests = [p.tool_request for c in chunks for p in c.content if p.tool_request is not None]
    assert [(r.ref, r.name, r.input) for r in requests] == [
        ('call_1', 'place_order', '{"dish": '),
        ('call_1', 'place_order', '"pho"}'),
        ('call_2', 'lookup_menu', '"laksa"'),
    ]
    assert final.message is not None
    assert [
        (p.tool_request.ref, p.tool_request.name, p.tool_request.input)
        for p in final.message.content
        if p.tool_request is not None
    ] == [('call_1', 'place_order', {'dish': 'pho'}), ('call_2', 'lookup_menu', 'laksa')]


@pytest.mark.asyncio
async def test_a_generated_image_streams_when_its_item_is_done() -> None:
    """The image arrives as a media chunk once its item is done, not only in the final response."""
    image = {'id': 'ig_1', 'type': 'image_generation_call', 'status': 'completed', 'result': 'iVBORw0KGgo='}
    events = [
        {'type': 'response.output_item.done', 'output_index': 0, 'item': image},
        _completed(response([image])),
    ]
    server = ResponsesServer(sse(events))

    chunks, _ = await _stream(server.genkit())

    media = [p.media for c in chunks for p in c.content if p.media is not None]
    assert [(m.url, m.content_type) for m in media] == [('data:image/png;base64,iVBORw0KGgo=', 'image/png')]


@pytest.mark.asyncio
async def test_an_image_call_with_an_empty_result_streams_no_media() -> None:
    """An image call whose result is empty has no image, so no media chunk or part comes back."""
    image = {'id': 'ig_1', 'type': 'image_generation_call', 'status': 'completed', 'result': ''}
    events = [
        {'type': 'response.output_item.done', 'output_index': 0, 'item': image},
        _completed(response([image, message('No image.')])),
    ]
    server = ResponsesServer(sse(events))

    chunks, result = await _stream(server.genkit())

    assert not [p for c in chunks for p in c.content if p.media is not None]
    assert result.message is not None
    assert all(p.media is None for p in result.message.content)


@pytest.mark.asyncio
@pytest.mark.parametrize('store', [True, False])
async def test_streamed_model_message_records_the_store_value_sent(store: bool) -> None:
    """metadata.openai.stored is set on the streaming path too."""
    server = ResponsesServer(sse([_completed(response([message('Pho.')]))]))

    _, result = await _stream(server.genkit(), config={'store': store})

    assert result.message is not None
    assert result.message.metadata == {'openai': {'responseId': 'resp_1', 'stored': store}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('tool', 'arguments', 'streamed_inputs'),
    [
        ('place_order', '{"dish":"', ['{"', 'dish":"']),
        ('lookup_menu', '{"input":"ph', []),
    ],
)
async def test_a_call_cut_by_the_token_cap_ends_with_length(
    tool: str, arguments: str, streamed_inputs: list[str]
) -> None:
    """A call cut by max_output_tokens finishes LENGTH as a custom part, and a held scalar-input call is not sent."""
    started = {'id': 'fc_1', 'type': 'function_call', 'call_id': 'call_1', 'name': tool, 'arguments': ''}
    cut = {**started, 'arguments': arguments, 'status': 'incomplete'}
    final = response([cut], status='incomplete', incomplete_details={'reason': 'max_output_tokens'})
    events = [
        {'type': 'response.output_item.added', 'output_index': 0, 'item': {**started, 'status': 'in_progress'}},
        _delta('response.function_call_arguments.delta', arguments[:2]),
        _delta('response.function_call_arguments.delta', arguments[2:]),
        {'type': 'response.function_call_arguments.done', 'output_index': 0, 'item_id': 'fc_1', 'arguments': arguments},
        {'type': 'response.output_item.done', 'output_index': 0, 'item': cut},
        _completed(final, 'response.incomplete'),
    ]
    server = ResponsesServer(sse(events), final)
    ai = _with_object_tool(server)

    @ai.tool()
    async def lookup_menu(dish: str) -> str:
        """Look up a dish."""
        return f'{dish}: in stock'

    chunks, streamed = await _stream(ai, tools=[tool], max_turns=1, return_tool_requests=True)
    plain = await ai.generate(model=MODEL, prompt='hi', tools=[tool], max_turns=1, return_tool_requests=True)

    requests = [p.tool_request for c in chunks for p in c.content if p.tool_request is not None]
    assert [r.input for r in requests] == streamed_inputs

    assert streamed.finish_reason == FinishReason.LENGTH, streamed.finish_message
    assert streamed.message == plain.message
    assert streamed.message is not None
    assert [p.custom for p in streamed.message.content] == [{'openai': {'type': 'function_call'}}]
