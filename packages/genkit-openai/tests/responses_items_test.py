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

"""Responses output items to parts, history replay, and the mapped response."""

from typing import Any

import httpx
import pytest
from genkit_openai import OpenAI
from genkit_openai._models._responses_items import input_from_messages
from responses_fakes import ResponsesServer, message, reasoning, response

from genkit import FinishReason, Genkit, GenkitError, Media, Message, ModelResponse, Part, Role

MODEL = OpenAI.responses_model('gpt-5-nano')


def _replay(*messages: Message) -> list[dict[str, Any]]:
    _, items = input_from_messages(list(messages))
    return items


def test_parts_without_envelopes_are_rebuilt_without_ids() -> None:
    """A model turn replays from Genkit fields; reasoning and custom parts are dropped."""
    msg = Message(
        role=Role.MODEL,
        content=[
            Part.from_reasoning('thinking'),
            Part.from_text('Hello'),
            Part(data={'a': 1}),
            Part(custom={'other': True}),
            Part.from_text('Bye'),
        ],
    )

    assert _replay(msg) == [
        {
            'type': 'message',
            'role': 'assistant',
            'content': [
                {'type': 'output_text', 'text': 'Hello', 'annotations': []},
                {'type': 'output_text', 'text': '{"a": 1}', 'annotations': []},
            ],
        },
        {
            'type': 'message',
            'role': 'assistant',
            'content': [{'type': 'output_text', 'text': 'Bye', 'annotations': []}],
        },
    ]


def test_media_in_a_model_turn_is_rejected() -> None:
    """Model media is INVALID_ARGUMENT."""
    plain = Message(role=Role.MODEL, content=[Part(media=Media(url='https://example.com/a.png'))])
    with pytest.raises(GenkitError) as raised:
        _replay(plain)
    assert raised.value.status == 'INVALID_ARGUMENT'


@pytest.mark.asyncio
async def test_response_mapping() -> None:
    """The reply maps to parts, the responseId, token usage with reasoning and cached tokens, and raw as sent."""
    reply = response(
        [reasoning('Thinking about pho.', 'Checking stock.'), message('Pho', 'is in stock.')],
        usage={
            'input_tokens': 10,
            'output_tokens': 20,
            'total_tokens': 30,
            'input_tokens_details': {'cached_tokens': 4},
            'output_tokens_details': {'reasoning_tokens': 8},
        },
    )
    server = ResponsesServer(reply)

    result = await server.genkit().generate(model=MODEL, prompt='hi')

    assert result.finish_reason == FinishReason.STOP, result.finish_message
    assert result.message is not None
    assert result.message.metadata == {'openai': {'responseId': 'resp_1', 'stored': False}}
    assert [p.reasoning for p in result.message.content[:2]] == ['Thinking about pho.', 'Checking stock.']
    assert result.text == 'Phois in stock.'
    assert result.usage is not None
    usage = result.usage
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (10, 20, 30)
    assert (usage.thoughts_tokens, usage.cached_content_tokens) == (8, 4)
    assert result.raw == reply


@pytest.mark.asyncio
@pytest.mark.parametrize('store', [True, False])
async def test_model_message_records_the_store_value_sent(store: bool) -> None:
    """metadata.openai.stored is the store value the request went out with."""
    server = ResponsesServer(response([message('ok')]))

    result = await server.genkit().generate(model=MODEL, prompt='hi', config={'store': store})

    assert server.bodies[0]['store'] is store
    assert result.message is not None
    assert result.message.metadata == {'openai': {'responseId': 'resp_1', 'stored': store}}


def _failed(result: ModelResponse, status: str) -> str:
    assert result.finish_reason == FinishReason.FAILED
    assert result.error is not None
    assert result.error.status == status
    return str(result.finish_message)


@pytest.mark.asyncio
async def test_refusal_is_blocked_with_finish_message() -> None:
    """A refusal is BLOCKED with its text as the finish message and no text part."""
    refusal = {
        'id': 'msg_1',
        'type': 'message',
        'role': 'assistant',
        'status': 'completed',
        'content': [{'type': 'refusal', 'refusal': "I can't help with that."}],
    }
    server = ResponsesServer(response([refusal]))

    result = await server.genkit().generate(model=MODEL, prompt='hi')

    assert result.finish_reason == FinishReason.BLOCKED
    assert result.finish_message == "I can't help with that."
    assert result.text == ''


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('reason', 'finish_reason'),
    [
        ('max_output_tokens', FinishReason.LENGTH),
        ('content_filter', FinishReason.BLOCKED),
        ('other', FinishReason.OTHER),
    ],
)
async def test_incomplete_maps_finish_reason(reason: str, finish_reason: FinishReason) -> None:
    """An incomplete response keeps its partial output and maps the reason."""
    server = ResponsesServer(response([message('Pho is')], status='incomplete', incomplete_details={'reason': reason}))

    result = await server.genkit().generate(model=MODEL, prompt='hi')

    assert result.finish_reason == finish_reason
    assert result.text == 'Pho is'


@pytest.mark.asyncio
async def test_cancelled_response_is_aborted() -> None:
    """A cancelled response keeps its partial output and finishes as aborted."""
    server = ResponsesServer(response([message('Pho is')], status='cancelled'))

    result = await server.genkit().generate(model=MODEL, prompt='hi')

    assert result.finish_reason == FinishReason.ABORTED
    assert result.finish_message == 'Response cancelled.'
    assert result.text == 'Pho is'


@pytest.mark.asyncio
async def test_failed_response_raises_with_mapped_status() -> None:
    """A failed response is an error, never an empty success."""
    server = ResponsesServer(
        response([], status='failed', error={'code': 'rate_limit_exceeded', 'message': 'Slow down.'})
    )

    result = await server.genkit().generate(model=MODEL, prompt='hi')

    assert 'Slow down.' in _failed(result, 'RESOURCE_EXHAUSTED')


@pytest.mark.asyncio
async def test_empty_completed_response_is_internal() -> None:
    """A completed response with no output can't be read."""
    server = ResponsesServer(response([]))

    result = await server.genkit().generate(model=MODEL, prompt='hi')

    _failed(result, 'INTERNAL')


@pytest.mark.asyncio
async def test_other_items_are_unimplemented() -> None:
    """An item other than a message or reasoning fails by name instead of being dropped."""
    server = ResponsesServer(response([{'id': 'ws_1', 'type': 'web_search_call', 'status': 'completed'}]))

    result = await server.genkit().generate(model=MODEL, prompt='hi')

    assert 'web_search_call' in _failed(result, 'UNIMPLEMENTED')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('code', 'status'),
    [
        ('invalid_prompt', 'INVALID_ARGUMENT'),
        ('invalid_image_url', 'INVALID_ARGUMENT'),
        ('image_content_policy_violation', 'INVALID_ARGUMENT'),
        ('vector_store_timeout', 'DEADLINE_EXCEEDED'),
        ('server_error', 'INTERNAL'),
        ('something_new', 'UNKNOWN'),
    ],
)
async def test_failed_response_codes_map_to_statuses(code: str, status: str) -> None:
    """A failed response's error code picks the status, so retry skips errors a retry can't fix."""
    server = ResponsesServer(response([], status='failed', error={'code': code, 'message': 'No.'}))

    result = await server.genkit().generate(model=MODEL, prompt='hi')

    _failed(result, status)


def _api_error(status_code: int, error_type: str, code: str | None) -> httpx.Response:
    body = {'error': {'message': 'Request refused.', 'type': error_type, 'param': None, 'code': code}}
    return httpx.Response(status_code, json=body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('status_code', 'error_type', 'code', 'status'),
    [
        (429, 'requests', 'rate_limit_exceeded', 'RESOURCE_EXHAUSTED'),
        (400, 'invalid_request_error', None, 'INVALID_ARGUMENT'),
    ],
)
async def test_http_errors_get_the_chat_completions_statuses(
    status_code: int, error_type: str, code: str | None, status: str
) -> None:
    """An HTTP error from /v1/responses fails with the status the same error gets on Chat Completions."""
    server = ResponsesServer(_api_error(status_code, error_type, code))
    chat_client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: _api_error(status_code, error_type, code)))
    chat_ai = Genkit(
        plugins=[OpenAI(api_key='test-key', client_options={'http_client': chat_client, 'max_retries': 0})]
    )

    responses_result = await server.genkit().generate(model=MODEL, prompt='hi')
    chat_result = await chat_ai.generate(model='openai/gpt-5-nano', prompt='hi')

    assert 'Request refused.' in _failed(responses_result, status)
    assert 'Request refused.' in _failed(chat_result, status)
    assert server.paths == ['/v1/responses']
