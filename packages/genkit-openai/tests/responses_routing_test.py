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

"""Which OpenAI API ai.generate calls, and what a Responses API tool loop sends back."""

import json
from typing import Any

import httpx
import pytest
from genkit_openai import Mistral, OpenAI, OpenAICompatible, OpenAIConfig
from pydantic import BaseModel

from genkit import FinishReason, Genkit, GenkitError, Message
from genkit.plugin_api import ActionKind

PLUGIN_KEY = 'sk-plugin'


def _completion(text: str = 'chat reply') -> dict[str, Any]:
    return {
        'id': 'chatcmpl-1',
        'object': 'chat.completion',
        'created': 0,
        'model': 'gpt-5',
        'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': text}}],
        'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
    }


def _response(output: list[dict[str, Any]], *, response_id: str = 'resp_1', **extra: Any) -> dict[str, Any]:
    return {
        'id': response_id,
        'object': 'response',
        'created_at': 0,
        'model': 'gpt-5.5-pro',
        'status': 'completed',
        'output': output,
        'usage': {
            'input_tokens': 10,
            'output_tokens': 5,
            'total_tokens': 15,
            'input_tokens_details': {'cached_tokens': 0},
            'output_tokens_details': {'reasoning_tokens': 3},
        },
        **extra,
    }


def _text_item(text: str = 'responses reply', item_id: str = 'msg_1') -> dict[str, Any]:
    return {
        'type': 'message',
        'id': item_id,
        'role': 'assistant',
        'status': 'completed',
        'content': [{'type': 'output_text', 'text': text, 'annotations': []}],
    }


class _Server:
    """A fake OpenAI endpoint that records requests and replays queued Responses API replies."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.responses: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path.endswith('/responses'):
            reply = self.responses.pop(0) if self.responses else _response([_text_item()])
            return httpx.Response(200, json=reply)
        return httpx.Response(200, json=_completion())

    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]


def _failed(response: Any) -> Any:  # noqa: ANN401
    assert response.finish_reason == FinishReason.FAILED
    assert response.error is not None
    return response.error


@pytest.fixture
def server() -> _Server:
    return _Server()


def _openai(server: _Server, *, base_url: str | None = None, api_key: str | None = PLUGIN_KEY) -> OpenAI:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(server.handler))
    return OpenAI(api_key=api_key, base_url=base_url, client_options={'http_client': http_client, 'max_retries': 0})


@pytest.fixture
def ai(server: _Server) -> Genkit:
    return Genkit(plugins=[_openai(server)])


# Routing


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'model',
    ['gpt-5.5-pro', 'gpt-5.5-pro-2026-04-23', 'gpt-5-pro', 'o3-pro', 'gpt-5.3-codex', 'codex-mini-latest'],
)
async def test_responses_only_ids_go_to_responses(ai: Genkit, server: _Server, model: str) -> None:
    """Pro and codex ids, dated or not, are sent to /v1/responses with no transport setting."""
    response = await ai.generate(model=f'openai/{model}', prompt='hi')

    assert response.text == 'responses reply'
    assert server.paths() == ['/v1/responses']
    [body] = server.bodies()
    assert body['model'] == model
    assert body['input'] == [{'role': 'user', 'content': [{'type': 'input_text', 'text': 'hi'}]}]
    assert body['store'] is False
    assert 'transport' not in body


@pytest.mark.asyncio
async def test_chat_model_stays_on_chat_completions_without_transport_key(ai: Genkit, server: _Server) -> None:
    """gpt-5 with transport='auto' goes to Chat Completions and sends no transport or tools key."""
    response = await ai.generate(model='openai/gpt-5', prompt='hi', config={'transport': 'auto'})

    assert response.text == 'chat reply'
    assert server.paths() == ['/v1/chat/completions']
    [body] = server.bodies()
    assert 'transport' not in body
    assert 'tools' not in body


@pytest.mark.asyncio
async def test_transport_responses_opts_a_chat_model_in(ai: Genkit, server: _Server) -> None:
    """`OpenAI.gpt('gpt-5.5', config=OpenAIConfig(transport='responses'))` calls /v1/responses."""
    response = await ai.generate(model=OpenAI.gpt('gpt-5.5', config=OpenAIConfig(transport='responses')), prompt='hi')

    assert response.text == 'responses reply'
    assert server.paths() == ['/v1/responses']
    assert server.bodies()[0]['model'] == 'gpt-5.5'


@pytest.mark.asyncio
async def test_config_model_override_routes_on_the_effective_id(ai: Genkit, server: _Server) -> None:
    """config.model naming a pro id routes to Responses even on the gpt-5 action."""
    await ai.generate(model='openai/gpt-5', prompt='hi', config={'model': 'gpt-5.5-pro'})

    assert server.paths() == ['/v1/responses']
    assert server.bodies()[0]['model'] == 'gpt-5.5-pro'


@pytest.mark.asyncio
async def test_chat_completions_transport_on_responses_only_id_raises(ai: Genkit, server: _Server) -> None:
    """transport='chat_completions' on o3-pro fails INVALID_ARGUMENT and sends nothing."""
    error = _failed(await ai.generate(model='openai/o3-pro', prompt='hi', config={'transport': 'chat_completions'}))

    assert error.status == 'INVALID_ARGUMENT'
    assert 'Responses API' in error.message
    assert server.requests == []


@pytest.mark.asyncio
async def test_transport_near_miss_raises(ai: Genkit, server: _Server) -> None:
    """transport='Responses' is not one of the values and raises before any request."""
    with pytest.raises(GenkitError) as raised:
        await ai.generate(model='openai/gpt-5', prompt='hi', config={'transport': 'Responses'})

    assert raised.value.status == 'INVALID_ARGUMENT'
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize('model', ['gpt-5.5-pro', 'gpt-5.3-codex'])
async def test_proxy_host_keeps_responses_only_ids_on_chat_completions(server: _Server, model: str) -> None:
    """Behind another base_url, pro and codex ids stay on Chat Completions unless transport='responses'."""
    ai = Genkit(plugins=[_openai(server, base_url='https://gateway.example/v1')])

    await ai.generate(model=f'openai/{model}', prompt='hi')
    await ai.generate(model=f'openai/{model}', prompt='hi', config={'transport': 'chat_completions'})
    await ai.generate(model=f'openai/{model}', prompt='hi', config={'transport': 'responses'})

    assert server.paths() == ['/v1/chat/completions', '/v1/chat/completions', '/v1/responses']


@pytest.mark.asyncio
async def test_tenant_key_reaches_responses(server: _Server) -> None:
    """A context.secrets key authenticates a Responses API call."""
    ai = Genkit(plugins=[_openai(server, api_key=None)])

    await ai.generate(model='openai/gpt-5.5-pro', prompt='hi', context={'secrets': {'api_key': 'sk-tenant'}})

    assert server.paths() == ['/v1/responses']
    assert server.requests[0].headers['authorization'] == 'Bearer sk-tenant'


@pytest.mark.asyncio
async def test_mistral_rejects_transport_responses(server: _Server) -> None:
    """Mistral targets serve Chat Completions only; transport='responses' fails before any request."""
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(server.handler))
    ai = Genkit(plugins=[Mistral(api_key='m-key', client_options={'http_client': http_client})])

    error = _failed(
        await ai.generate(model='mistral/mistral-small-latest', prompt='hi', config={'transport': 'responses'})
    )

    assert error.status == 'INVALID_ARGUMENT'
    assert server.requests == []


@pytest.mark.asyncio
async def test_openai_compatible_rejects_transport_responses(server: _Server) -> None:
    """OpenAICompatible serves Chat Completions only; transport='responses' fails before any request."""
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(server.handler))
    plugin = OpenAICompatible(
        name='router', base_url='https://router.example/v1', api_key='k', client_options={'http_client': http_client}
    )
    ai = Genkit(plugins=[plugin])

    error = _failed(await ai.generate(model='router/gpt-5.5-pro', prompt='hi', config={'transport': 'responses'}))

    assert error.status == 'INVALID_ARGUMENT'
    assert "OpenAI's own models" in error.message
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'config', [{'previous_response_id': 'resp_1'}, {'reasoning_summary': 'auto'}], ids=['previous', 'summary']
)
async def test_responses_settings_on_chat_completions_raise(ai: Genkit, server: _Server, config: dict) -> None:
    """Responses API settings on a Chat Completions call fail INVALID_ARGUMENT naming the setting."""
    error = _failed(await ai.generate(model='openai/gpt-5', prompt='hi', config=config))

    assert error.status == 'INVALID_ARGUMENT'
    assert next(iter(config)) in error.message
    assert server.requests == []


@pytest.mark.asyncio
async def test_config_tools_pass_through_on_chat_completions_behind_gateway(server: _Server) -> None:
    """Behind another base_url, config tools go out on Chat Completions, after the request's function tools."""
    ai = Genkit(plugins=[_openai(server, base_url='https://gateway.example/v1')])

    await ai.generate(model='openai/gpt-5', prompt='hi', config={'tools': [{'type': 'web_search'}]})

    assert server.paths() == ['/v1/chat/completions']
    [body] = server.bodies()
    assert body['tools'] == [{'type': 'web_search'}]
    assert 'tool_choice' not in body


@pytest.mark.asyncio
async def test_config_tools_on_openai_host_go_to_responses(ai: Genkit, server: _Server) -> None:
    """On OpenAI's host, config tools send a chat model's call to the Responses API."""
    await ai.generate(model='openai/gpt-5', prompt='hi', config={'tools': [{'type': 'web_search'}]})

    assert server.paths() == ['/v1/responses']
    assert server.bodies()[0]['tools'] == [{'type': 'web_search'}]


@pytest.mark.asyncio
async def test_config_tools_with_chat_completions_transport_fail(ai: Genkit, server: _Server) -> None:
    """On OpenAI's host, config tools with transport='chat_completions' fail before any request."""
    error = _failed(
        await ai.generate(
            model='openai/gpt-5',
            prompt='hi',
            config={'tools': [{'type': 'web_search'}], 'transport': 'chat_completions'},
        )
    )

    assert error.status == 'INVALID_ARGUMENT'
    assert 'config tools' in error.message
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize('model', ['gpt-5', 'gpt-5.5-pro'])
async def test_client_executed_config_tools_raise(ai: Genkit, server: _Server, model: str) -> None:
    """A function entry in config tools fails on both APIs: functions go in generate(tools=...)."""
    error = _failed(
        await ai.generate(model=f'openai/{model}', prompt='hi', config={'tools': [{'type': 'function', 'name': 'f'}]})
    )

    assert error.status == 'INVALID_ARGUMENT'
    assert "'function'" in error.message
    assert server.requests == []


@pytest.mark.asyncio
async def test_chat_only_setting_on_responses_raises(ai: Genkit, server: _Server) -> None:
    """A Chat Completions setting on a Responses-only id fails naming the setting and why it went there."""
    error = _failed(await ai.generate(model='openai/gpt-5.5-pro', prompt='hi', config={'frequency_penalty': 0.5}))

    assert error.status == 'INVALID_ARGUMENT'
    assert 'frequency_penalty' in error.message
    assert 'served only by the Responses API' in error.message
    assert server.requests == []


# gpt-6-astra and gpt-6.1-sol


class Order(BaseModel):
    dish: str


def _define_tool(ai: Genkit) -> None:
    @ai.tool()
    async def place_order(order: Order) -> str:
        """Place an order."""
        return f'ordered {order.dish}'


@pytest.mark.asyncio
@pytest.mark.parametrize('model', ['gpt-6-astra', 'gpt-6.1-sol'])
async def test_gpt_6_astra_without_tools_stays_on_chat_completions(ai: Genkit, server: _Server, model: str) -> None:
    """Without function tools, gpt-6-astra and gpt-6.1-sol use Chat Completions."""
    await ai.generate(model=f'openai/{model}', prompt='hi')

    assert server.paths() == ['/v1/chat/completions']


@pytest.mark.asyncio
@pytest.mark.parametrize('model', ['gpt-6-astra', 'gpt-6-astra-2026-01-01', 'gpt-6.1-sol'])
async def test_gpt_6_astra_with_tools_goes_to_responses(ai: Genkit, server: _Server, model: str) -> None:
    """Function tools on gpt-6-astra, dated or not, send the call to the Responses API as functions."""
    _define_tool(ai)

    await ai.generate(model=f'openai/{model}', prompt='order soup', tools=['place_order'])

    assert server.paths() == ['/v1/responses']
    [tool] = server.bodies()[0]['tools']
    assert tool['type'] == 'function'
    assert tool['name'] == 'place_order'
    assert tool['strict'] is True
    assert tool['parameters']['additionalProperties'] is False


@pytest.mark.asyncio
async def test_gpt_6_astra_tools_with_chat_completions_transport_raise(ai: Genkit, server: _Server) -> None:
    """transport='chat_completions' with function tools on gpt-6-astra fails before any request."""
    _define_tool(ai)

    error = _failed(
        await ai.generate(
            model='openai/gpt-6-astra',
            prompt='order soup',
            tools=['place_order'],
            config={'transport': 'chat_completions'},
        )
    )

    assert error.status == 'INVALID_ARGUMENT'
    assert server.requests == []


@pytest.mark.asyncio
async def test_gpt_6_astra_tools_with_chat_only_setting_says_why(ai: Genkit, server: _Server) -> None:
    """A chat-only setting on an auto-routed gpt-6-astra tool call names the tools as the reason."""
    _define_tool(ai)

    error = _failed(
        await ai.generate(model='openai/gpt-6-astra', prompt='order soup', tools=['place_order'], config={'seed': 1})
    )

    assert 'seed' in error.message
    assert 'takes function tools only on the Responses API' in error.message


@pytest.mark.asyncio
async def test_gpt_6_astra_tools_on_proxy_host_stay_on_chat_completions(server: _Server) -> None:
    """Behind another base_url, gpt-6-astra with tools is not rerouted."""
    ai = Genkit(plugins=[_openai(server, base_url='https://gateway.example/v1')])
    _define_tool(ai)

    await ai.generate(model='openai/gpt-6-astra', prompt='order soup', tools=['place_order'])

    assert server.paths() == ['/v1/chat/completions']


# Tool loop and replay


def _loop_replies() -> list[dict[str, Any]]:
    first = _response(
        [
            {
                'type': 'reasoning',
                'id': 'rs_1',
                'summary': [{'type': 'summary_text', 'text': 'Need to order.'}],
                'encrypted_content': 'enc-1',
            },
            {
                'type': 'function_call',
                'id': 'fc_1',
                'call_id': 'call_1',
                'name': 'place_order',
                'arguments': '{"dish": "soup"}',
                'status': 'completed',
            },
        ],
        response_id='resp_1',
    )
    second = _response([_text_item('Your soup is ordered.', 'msg_2')], response_id='resp_2')
    return [first, second]


@pytest.mark.asyncio
async def test_tool_loop_replays_reasoning_and_function_call(ai: Genkit, server: _Server) -> None:
    """The second request carries the reasoning item, the function call with ids, and the tool output."""
    _define_tool(ai)
    server.responses = _loop_replies()

    response = await ai.generate(model='openai/gpt-5.5-pro', prompt='order soup', tools=['place_order'])

    assert response.text == 'Your soup is ordered.'
    first, second = server.bodies()
    assert first['include'] == ['reasoning.encrypted_content']
    assert second['store'] is False
    assert second['include'] == ['reasoning.encrypted_content']
    assert second['input'] == [
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'order soup'}]},
        {
            'type': 'reasoning',
            'id': 'rs_1',
            'summary': [{'type': 'summary_text', 'text': 'Need to order.'}],
            'encrypted_content': 'enc-1',
        },
        {
            'type': 'function_call',
            'call_id': 'call_1',
            'name': 'place_order',
            'arguments': '{"dish": "soup"}',
            'id': 'fc_1',
        },
        {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'ordered soup'},
    ]


@pytest.mark.asyncio
async def test_history_survives_json_round_trip(ai: Genkit, server: _Server) -> None:
    """A history dumped to JSON and loaded back replays the same items as the live one."""
    _define_tool(ai)
    server.responses = _loop_replies()
    response = await ai.generate(model='openai/gpt-5.5-pro', prompt='order soup', tools=['place_order'])
    live = server.bodies()[1]['input']

    history = [Message.model_validate(m) for m in json.loads(json.dumps([m.model_dump() for m in response.messages]))]
    server.responses = [_response([_text_item('Anything else?', 'msg_3')], response_id='resp_3')]
    await ai.generate(model='openai/gpt-5.5-pro', messages=history, prompt='thanks', tools=['place_order'])

    replay = server.bodies()[2]['input']
    assert replay[: len(live)] == live
    assert replay[len(live)] == {
        'type': 'message',
        'id': 'msg_2',
        'role': 'assistant',
        'status': 'completed',
        'content': [{'type': 'output_text', 'text': 'Your soup is ordered.', 'annotations': []}],
    }


@pytest.mark.asyncio
async def test_previous_response_id_sends_only_the_new_turn(ai: Genkit, server: _Server) -> None:
    """With previous_response_id matching a model turn, only later messages are sent; instructions stay."""
    server.responses = [_response([_text_item('Hello!', 'msg_1')], response_id='resp_1')]
    first = await ai.generate(model='openai/gpt-5.5-pro', system='Be brief.', prompt='hi', config={'store': True})

    await ai.generate(
        model='openai/gpt-5.5-pro',
        messages=first.messages,
        prompt='and again',
        config={'store': True, 'previous_response_id': 'resp_1'},
    )

    body = server.bodies()[1]
    assert body['previous_response_id'] == 'resp_1'
    assert body['store'] is True
    assert body['instructions'] == 'Be brief.'
    assert body['input'] == [{'role': 'user', 'content': [{'type': 'input_text', 'text': 'and again'}]}]
    assert 'include' not in body


@pytest.mark.asyncio
async def test_responses_action_advertises_transport_enum(server: _Server) -> None:
    """The Dev UI config form for an OpenAI chat model lists the transport values."""
    action = await _openai(server).resolve(ActionKind.MODEL, 'gpt-5.5')

    assert action is not None
    props = action.metadata['model']['customOptions']['properties']  # type: ignore[index]
    transport = props['transport']
    values = transport.get('enum') or next(o['enum'] for o in transport['anyOf'] if 'enum' in o)
    assert values == ['auto', 'chat_completions', 'responses']
    assert 'previousResponseId' in props
    assert 'reasoningSummary' in props


@pytest.mark.asyncio
async def test_stored_refusal_replays_without_store(ai: Genkit, server: _Server) -> None:
    """A refusal turn from a stored response replays as a plain assistant message once store is off."""
    refusal = {
        'type': 'message',
        'id': 'msg_1',
        'role': 'assistant',
        'status': 'completed',
        'content': [{'type': 'refusal', 'refusal': 'no'}],
    }
    server.responses = [_response([{'type': 'reasoning', 'id': 'rs_1', 'summary': []}, refusal], response_id='r1')]
    first = await ai.generate(model='openai/gpt-5.5-pro', prompt='bad', config={'store': True})
    assert first.finish_reason == FinishReason.BLOCKED

    second = await ai.generate(model='openai/gpt-5.5-pro', messages=first.messages, prompt='ok then')

    assert second.error is None
    assert server.bodies()[1]['input'][1] == {'role': 'assistant', 'content': 'no'}
