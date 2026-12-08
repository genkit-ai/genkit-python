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

"""Which API a request goes to, and what each API refuses."""

import dataclasses
from typing import Any, cast

import httpx
import pytest
from genkit_openai import Mistral, OpenAI, OpenAICompatible, OpenAIConfig
from genkit_openai._models._transport import resolve_transport
from responses_fakes import ResponsesServer

from genkit import FinishReason, Genkit, GenkitError, ModelResponse
from genkit.plugin_api import ActionKind


def _failed(response: ModelResponse, status: str) -> str:
    assert response.finish_reason == FinishReason.FAILED
    assert response.error is not None
    assert response.error.status == status
    return str(response.finish_message)


@pytest.mark.parametrize(
    ('requested', 'plugin_default', 'model', 'on_openai', 'expected'),
    [
        (None, None, 'o3-pro', True, 'responses'),
        (None, None, 'o3-pro-2025-06-10', True, 'responses'),
        (None, None, 'gpt-5.5', True, 'chat_completions'),
        (None, None, 'o3-pro', False, 'chat_completions'),
        (None, 'responses', 'gpt-5.5', True, 'responses'),
        (None, 'chat_completions', 'o3-pro', True, 'chat_completions'),
        ('chat_completions', 'responses', 'o3-pro', True, 'chat_completions'),
        ('responses', None, 'gpt-5.5', False, 'responses'),
    ],
)
def test_resolve_transport_precedence(
    requested: Any,  # noqa: ANN401
    plugin_default: Any,  # noqa: ANN401
    model: str,
    on_openai: bool,
    expected: str,
) -> None:
    """Request beats plugin beats the curated default, which applies only on OpenAI's host."""
    assert (
        resolve_transport(requested=requested, plugin_default=plugin_default, model=model, on_openai=on_openai)
        == expected
    )


@pytest.mark.asyncio
async def test_responses_only_model_goes_to_responses() -> None:
    """openai/o3-pro is sent to /v1/responses, gpt-5.5 to /v1/chat/completions."""
    server = ResponsesServer()
    ai = server.genkit()

    await ai.generate(model='openai/o3-pro', prompt='hi')
    await ai.generate(model='openai/gpt-5.5', prompt='hi')

    assert server.paths == ['/v1/responses', '/v1/chat/completions']


@pytest.mark.asyncio
async def test_responses_only_model_behind_another_host_stays_on_chat() -> None:
    """Behind a gateway the curated default does not apply; an explicit transport does."""
    server = ResponsesServer()
    ai = server.genkit(base_url='https://gateway.example/v1')

    await ai.generate(model='openai/o3-pro', prompt='hi')
    await ai.generate(model='openai/o3-pro', prompt='hi', config={'transport': 'responses'})

    assert server.paths == ['/v1/chat/completions', '/v1/responses']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('base_url', 'path'),
    [
        ('https://api.openai.com/v1', '/v1/responses'),
        ('https://eu.api.openai.com/v1', '/v1/responses'),
        ('https://us.api.openai.com/v1', '/v1/responses'),
        ('https://jp.api.openai.com/v1', '/v1/responses'),
        ('https://api.openai.com:443/v1', '/v1/responses'),
        ('http://api.openai.com/v1', '/v1/chat/completions'),
        ('https://api.openai.com:8443/v1', '/v1/chat/completions'),
        ('https://api.openai.com.proxy.example/v1', '/v1/chat/completions'),
        ('https://notapi.openai.com/v1', '/v1/chat/completions'),
    ],
)
async def test_curated_default_applies_only_on_openai_hosts(base_url: str, path: str) -> None:
    """api.openai.com and every *.api.openai.com host count as OpenAI's own over https on the default port."""
    server = ResponsesServer()
    ai = server.genkit(base_url=base_url)

    await ai.generate(model='openai/o3-pro', prompt='hi')

    assert server.paths == [path]


@pytest.mark.asyncio
async def test_plugin_transport_and_request_override() -> None:
    """OpenAI(transport='responses') sends gpt-5.5 to Responses; a request can send it back to chat."""
    server = ResponsesServer()
    ai = server.genkit(transport='responses')

    await ai.generate(model='openai/gpt-5.5', prompt='hi')
    await ai.generate(model='openai/gpt-5.5', prompt='hi', config={'transport': 'chat_completions'})

    assert server.paths == ['/v1/responses', '/v1/chat/completions']


@pytest.mark.asyncio
async def test_explicit_chat_transport_wins_for_responses_only_model() -> None:
    """transport='chat_completions' on o3-pro goes to Chat Completions."""
    server = ResponsesServer()
    ai = server.genkit()

    await ai.generate(model='openai/o3-pro', prompt='hi', config={'transport': 'chat_completions'})

    assert server.paths == ['/v1/chat/completions']


def test_plugin_rejects_unknown_transport() -> None:
    """A near-miss plugin transport fails at construction."""
    with pytest.raises(ValueError, match='Responses'):
        OpenAI(transport=cast(Any, 'Responses'))


def test_mistral_target_rejects_responses_transport() -> None:
    """Mistral serves Chat Completions only."""
    with pytest.raises(ValueError, match='Mistral'):
        OpenAI(provider='mistral', transport='responses')


@pytest.mark.asyncio
async def test_request_rejects_unknown_transport() -> None:
    """A near-miss request transport is INVALID_ARGUMENT and nothing is sent."""
    server = ResponsesServer()
    ai = server.genkit()

    with pytest.raises(GenkitError) as raised:
        await ai.generate(model='openai/gpt-5.5', prompt='hi', config={'transport': 'Responses'})

    assert raised.value.status == 'INVALID_ARGUMENT'
    assert server.requests == []


@pytest.mark.parametrize(
    'config',
    [
        {'previousResponseId': 'resp_1'},
        {'reasoningSummary': 'auto'},
        {'strict': False},
        {'tools': [{'type': 'web_search'}]},
    ],
)
@pytest.mark.asyncio
async def test_chat_rejects_responses_only_fields(config: dict[str, Any]) -> None:
    """A Responses-only field on Chat Completions fails naming the field; nothing is sent."""
    server = ResponsesServer()
    ai = server.genkit()

    response = await ai.generate(model='openai/gpt-5.5', prompt='hi', config=config)

    assert f"{next(iter(config))} needs transport='responses'" in _failed(response, 'INVALID_ARGUMENT')
    assert server.requests == []


@pytest.mark.parametrize(
    'config',
    [
        {'previousResponseId': ''},
        {'previousResponseId': None},
        {'reasoningSummary': ''},
        {'reasoningSummary': None},
        {'tools': []},
        {'tools': None},
    ],
)
@pytest.mark.asyncio
async def test_chat_treats_empty_responses_only_fields_as_unset(config: dict[str, Any]) -> None:
    """An empty or null previous_response_id, reasoning_summary or tools is not refused on chat and is not sent."""
    server = ResponsesServer()
    ai = server.genkit()

    await ai.generate(model='openai/gpt-5.5', prompt='hi', config=config)

    assert [body for _, body in server.requests] == [
        {'messages': [{'role': 'user', 'content': 'hi'}], 'model': 'gpt-5.5'}
    ]


@pytest.mark.parametrize(
    'tool_type', ['function', 'custom', 'computer', 'computer_use_preview', 'local_shell', 'shell', 'apply_patch']
)
def test_config_tools_rejects_tools_the_app_runs(tool_type: str) -> None:
    """Config tools takes only tools OpenAI runs; the rest would come back as calls the plugin can't answer."""
    with pytest.raises(ValueError, match='Genkit tools'):
        OpenAIConfig(tools=[{'type': tool_type, 'name': 'lookup'}])


@pytest.mark.parametrize('require_approval', [None, 'always', {'never': {'tool_names': ['search']}}])
def test_config_tools_rejects_mcp_that_asks_for_approval(require_approval: object) -> None:
    """An mcp tool that may ask for approval would return an mcp_approval_request the plugin can't answer."""
    tool: dict[str, Any] = {'type': 'mcp', 'server_label': 'docs', 'server_url': 'https://mcp.example/sse'}
    if require_approval is not None:
        tool['require_approval'] = require_approval
    with pytest.raises(ValueError, match='require_approval: "never"'):
        OpenAIConfig(tools=[tool])


def test_config_tools_takes_mcp_that_never_asks_for_approval() -> None:
    """require_approval 'never' lets OpenAI run the mcp tool to the end."""
    tool = {'type': 'mcp', 'server_label': 'docs', 'server_url': 'https://mcp.example/sse', 'require_approval': 'never'}
    assert OpenAIConfig(tools=[tool]).tools == [tool]


@pytest.mark.asyncio
async def test_mcp_that_asks_for_approval_fails_before_any_request() -> None:
    """The mcp check is INVALID_ARGUMENT through generate, with nothing sent."""
    server = ResponsesServer()
    ai = server.genkit()
    tool = {'type': 'mcp', 'server_label': 'docs', 'server_url': 'https://mcp.example/sse'}

    with pytest.raises(GenkitError) as raised:
        await ai.generate(model='openai/o3-pro', prompt='hi', config={'tools': [tool]})

    assert raised.value.status == 'INVALID_ARGUMENT'
    assert 'require_approval: "never"' in raised.value.message
    assert server.requests == []


@pytest.mark.asyncio
async def test_chat_body_unchanged_by_transport_and_new_fields() -> None:
    """transport='chat_completions' adds nothing to the chat body."""
    server = ResponsesServer()
    ai = server.genkit()

    await ai.generate(model='openai/gpt-5.5', prompt='hi', config={'temperature': 0.5})
    await ai.generate(model='openai/gpt-5.5', prompt='hi', config={'temperature': 0.5, 'transport': 'chat_completions'})

    first, second = (body for _, body in server.requests)
    assert (
        first
        == second
        == {
            'messages': [{'role': 'user', 'content': 'hi'}],
            'model': 'gpt-5.5',
            'temperature': 0.5,
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'model',
    ['gpt-6-astra', 'gpt-6.1-sol', 'gpt-6-astra-healthcare', 'gpt-6.1-sol-healthcare', 'gpt-6-astra-2026-09-15'],
)
async def test_no_tools_model_refuses_tools_on_chat_only(model: str) -> None:
    """Tools on Chat Completions fail naming the transport; the same request on Responses is sent."""
    server = ResponsesServer()
    ai = server.genkit()

    @ai.tool()
    async def lookup_menu(dish: str) -> str:
        """Look up a dish."""
        return dish

    response = await ai.generate(model=f'openai/{model}', prompt='hi', tools=['lookup_menu'])
    assert 'Responses API' in _failed(response, 'INVALID_ARGUMENT')
    assert server.requests == []

    await ai.generate(model=OpenAI.responses_model(model), prompt='hi', tools=['lookup_menu'])
    assert server.paths == ['/v1/responses']
    assert server.bodies[0]['tools'][0]['name'] == 'lookup_menu'


@pytest.mark.asyncio
async def test_no_tools_model_refuses_tools_on_a_regional_openai_host() -> None:
    """A regional *.api.openai.com host gets the same Chat Completions tools check as api.openai.com."""
    server = ResponsesServer()
    ai = server.genkit(base_url='https://jp.api.openai.com/v1')

    @ai.tool()
    async def lookup_menu(dish: str) -> str:
        """Look up a dish."""
        return dish

    response = await ai.generate(model='openai/gpt-6-astra', prompt='hi', tools=['lookup_menu'])
    assert 'Responses API' in _failed(response, 'INVALID_ARGUMENT')
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('model', 'config'),
    [
        ('gpt-5-search-api', {}),
        ('gpt-5-search-api-2025-10-14', {}),
        ('gpt-5.5', {'version': 'gpt-5-search-api'}),
    ],
)
async def test_tools_off_catalog_model_refuses_tools_on_chat(model: str, config: dict[str, Any]) -> None:
    """On OpenAI's host, tools for a wire model whose catalog entry has tools=False fail; nothing is sent."""
    server = ResponsesServer()
    ai = server.genkit()

    @ai.tool()
    async def lookup_menu(dish: str) -> str:
        """Look up a dish."""
        return dish

    response = await ai.generate(model=f'openai/{model}', prompt='hi', tools=['lookup_menu'], config=config)
    assert 'does not support tools' in _failed(response, 'INVALID_ARGUMENT')
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize('model', ['gpt-6-astra', 'gpt-5-search-api'])
async def test_no_tools_model_sends_tools_to_a_gateway_on_chat(model: str) -> None:
    """Behind a custom base URL no Chat Completions tools check applies; the request goes out with its tools."""
    server = ResponsesServer()
    ai = server.genkit(base_url='https://gateway.example.com/v1')

    @ai.tool()
    async def lookup_menu(dish: str) -> str:
        """Look up a dish."""
        return dish

    await ai.generate(model=f'openai/{model}', prompt='hi', tools=['lookup_menu'])

    assert server.paths == ['/v1/chat/completions']
    assert server.requests[0][1]['tools'][0]['function']['name'] == 'lookup_menu'


@pytest.mark.asyncio
async def test_compatible_and_mistral_reject_responses_transport() -> None:
    """Chat-only plugins refuse transport='responses'."""
    requests: list[httpx.Request] = []
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: requests.append(r) or httpx.Response(500)))
    options = {'http_client': http_client, 'max_retries': 0}
    ai = Genkit(
        plugins=[
            OpenAICompatible(name='local', base_url='http://localhost:1/v1', client_options=options),
            Mistral(api_key='test-key', client_options=options),
        ]
    )

    for model in ('local/llama', 'mistral/mistral-small-latest'):
        response = await ai.generate(model=model, prompt='hi', config={'transport': 'responses'})
        assert 'only by OpenAI()' in _failed(response, 'INVALID_ARGUMENT')
    assert requests == []


@pytest.mark.asyncio
async def test_compatible_and_mistral_refuse_responses_fields_without_a_transport_hint() -> None:
    """Chat-only plugins name the field and don't suggest a transport they can't serve."""
    requests: list[httpx.Request] = []
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: requests.append(r) or httpx.Response(500)))
    options = {'http_client': http_client, 'max_retries': 0}
    ai = Genkit(
        plugins=[
            OpenAICompatible(name='local', base_url='http://localhost:1/v1', client_options=options),
            Mistral(api_key='test-key', client_options=options),
        ]
    )

    for model in ('local/llama', 'mistral/mistral-small-latest'):
        response = await ai.generate(model=model, prompt='hi', config={'reasoningSummary': 'auto'})
        message = _failed(response, 'INVALID_ARGUMENT')
        assert 'reasoningSummary needs the Responses API, which only OpenAI() serves' in message
        assert 'transport=' not in message
    assert requests == []


def test_responses_model_pins_transport() -> None:
    """responses_model keeps the user config, pins the transport, and survives a version replace."""
    ref = OpenAI.responses_model('gpt-5.5', config=OpenAIConfig(temperature=0.2))

    assert ref.name == 'openai/gpt-5.5'
    assert ref.config_schema is OpenAIConfig
    assert ref.config is not None
    assert ref.config.transport == 'responses'
    assert ref.config.temperature == 0.2
    replaced = dataclasses.replace(ref, version='gpt-5.5-2026-04-23')
    assert replaced.config is not None
    assert replaced.config.transport == 'responses'


@pytest.mark.asyncio
async def test_ref_version_is_the_wire_model_and_picks_the_api() -> None:
    """A ref's version is the model id sent, and routing reads it instead of the action's id."""
    server = ResponsesServer()
    ai = server.genkit()

    await ai.generate(
        model=dataclasses.replace(OpenAI.responses_model('gpt-5.5'), version='gpt-5.5-2026-04-23'), prompt='hi'
    )
    await ai.generate(model=dataclasses.replace(OpenAI.gpt('gpt-5.5'), version='gpt-5.5-pro-2026-04-23'), prompt='hi')
    await ai.generate(model=dataclasses.replace(OpenAI.gpt('o3-pro'), version='o3-2025-04-16'), prompt='hi')

    assert server.paths == ['/v1/responses', '/v1/responses', '/v1/chat/completions']
    assert [body['model'] for _, body in server.requests] == [
        'gpt-5.5-2026-04-23',
        'gpt-5.5-pro-2026-04-23',
        'o3-2025-04-16',
    ]


def test_responses_model_rejects_chat_transport() -> None:
    """A chat transport in the accessor's own config conflicts."""
    with pytest.raises(GenkitError) as raised:
        OpenAI.responses_model('gpt-5.5', config=OpenAIConfig(transport='chat_completions'))
    assert raised.value.status == 'INVALID_ARGUMENT'


def test_mistral_has_no_responses_model() -> None:
    """Mistral.responses_model points at Mistral.model."""
    with pytest.raises(GenkitError, match='Mistral.model'):
        Mistral.responses_model('mistral-small-latest')


@pytest.mark.asyncio
async def test_request_chat_transport_beats_responses_model() -> None:
    """A request-level transport wins over the accessor's pin."""
    server = ResponsesServer()
    ai = server.genkit()

    await ai.generate(model=OpenAI.responses_model('gpt-5.5'), prompt='hi', config={'transport': 'chat_completions'})

    assert server.paths == ['/v1/chat/completions']


_RESPONSES_OPTIONS = {'transport', 'previousResponseId', 'reasoningSummary', 'strict', 'tools'}


def _options(action: Any) -> set[str]:  # noqa: ANN401
    return set(cast(dict[str, Any], action.metadata['model'])['customOptions']['properties'])


@pytest.mark.asyncio
async def test_published_schema_shows_responses_options_only_where_served() -> None:
    """OpenAI actions publish the Responses options; Mistral and OpenAICompatible actions don't."""
    openai_action = await OpenAI(api_key='k').resolve(ActionKind.MODEL, 'gpt-5.5')
    mistral_action = await Mistral(api_key='k').resolve(ActionKind.MODEL, 'mistral-small-latest')
    compatible_action = await OpenAICompatible(name='local', base_url='http://localhost:1/v1').resolve(
        ActionKind.MODEL, 'llama'
    )

    assert _RESPONSES_OPTIONS <= _options(openai_action)
    assert not _RESPONSES_OPTIONS & _options(mistral_action)
    assert not _RESPONSES_OPTIONS & _options(compatible_action)


@pytest.mark.asyncio
async def test_retired_responses_only_id_resolves_with_responses_only_supports() -> None:
    """A curated id outside the catalog resolves with media, without tools or constrained output."""
    action = await OpenAI(api_key='k').resolve(ActionKind.MODEL, 'gpt-5.1-codex')

    assert action is not None
    supports = cast(dict[str, Any], action.metadata['model'])['supports']
    assert supports['media'] is True
    assert supports['tools'] is False
    assert 'constrained' not in supports
