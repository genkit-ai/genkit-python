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

"""OpenAICompatible against a fake OpenAI-compatible server, driven through ai.generate and ai.embed."""

import json
from collections.abc import Callable
from typing import Any, cast

import httpx
import pytest
from genkit_openai import OpenAI, OpenAICompatible, OpenAIConfig
from pydantic import BaseModel

from genkit import Genkit, GenkitError
from genkit.plugin_api import ActionKind

BASE_URL = 'https://router.example.com/api/v1'


class FakeServer:
    """Answers chat, embeddings and /models like an OpenAI-compatible server, and records requests."""

    def __init__(
        self,
        *,
        model_ids: list[str] | None = None,
        models_response: httpx.Response | None = None,
        chat_handler: Callable[[dict[str, Any]], httpx.Response] | None = None,
    ) -> None:
        self.requests: list[httpx.Request] = []
        self._model_ids = model_ids
        self._models_response = models_response
        self._chat_handler = chat_handler

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path.endswith('/models'):
            if self._models_response is not None:
                return self._models_response
            if self._model_ids is None:
                return httpx.Response(404, json={'error': {'message': 'Not found', 'type': 'not_found'}})
            data = [{'id': i, 'object': 'model', 'created': 0, 'owned_by': 'x'} for i in self._model_ids]
            return httpx.Response(200, json={'object': 'list', 'data': data})
        body = json.loads(request.content)
        if path.endswith('/embeddings'):
            data = [{'object': 'embedding', 'index': i, 'embedding': [0.1, 0.2]} for i, _ in enumerate(body['input'])]
            return httpx.Response(
                200,
                json={
                    'object': 'list',
                    'data': data,
                    'model': body['model'],
                    'usage': {'prompt_tokens': 1, 'total_tokens': 1},
                },
            )
        if self._chat_handler is not None:
            return self._chat_handler(body)
        return httpx.Response(
            200,
            json={
                'id': 'chatcmpl-1',
                'object': 'chat.completion',
                'created': 0,
                'model': body['model'],
                'choices': [
                    {'index': 0, 'message': {'role': 'assistant', 'content': 'Rise & Shine'}, 'finish_reason': 'stop'}
                ],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
            },
        )

    def body(self, index: int = -1) -> dict[str, Any]:
        return json.loads(self.requests[index].content)

    def auth(self, index: int = -1) -> str | None:
        return self.requests[index].headers.get('authorization')


def _plugin(
    server: FakeServer,
    *,
    name: str = 'router',
    client_options: dict[str, Any] | None = None,
    **kwargs: Any,  # noqa: ANN401
) -> OpenAICompatible:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(server.handler))
    merged = {'http_client': http_client, **(client_options or {})}
    return OpenAICompatible(name=name, base_url=BASE_URL, client_options=merged, **kwargs)


@pytest.mark.parametrize(
    'server_id',
    ['meta-llama/llama-3.3-70b-instruct', 'openai/gpt-4o', 'google/gemini-2.5-pro'],
    ids=['vendor-slash', 'openai-prefixed', 'pro-suffix'],
)
@pytest.mark.asyncio
async def test_generate_sends_the_server_id_as_written(server_id: str) -> None:
    """`<name>/<id>` sends `<id>` untouched, including ids that start with openai/ or end in -pro."""
    server = FakeServer()
    router = _plugin(server, api_key='sk-router')
    ai = Genkit(plugins=[router])

    by_string = await ai.generate(model=f'router/{server_id}', prompt='Name a bakery.')
    by_ref = await ai.generate(model=router.model(server_id), prompt='Name a bakery.')

    assert by_string.text == by_ref.text == 'Rise & Shine'
    assert [server.body(0)['model'], server.body(1)['model']] == [server_id, server_id]
    assert str(server.requests[0].url) == f'{BASE_URL}/chat/completions'
    assert server.auth() == 'Bearer sk-router'


@pytest.mark.asyncio
async def test_model_ref_carries_typed_config() -> None:
    """`router.model(id, config=...)` is an OpenAIConfig ref; its config reaches the request."""
    server = FakeServer()
    router = _plugin(server, api_key='k')
    ai = Genkit(plugins=[router])

    await ai.generate(model=router.model('qwen/qwen3', config=OpenAIConfig(temperature=0.2)), prompt='hi')

    assert router.model('qwen/qwen3').config_schema is OpenAIConfig
    assert server.body()['temperature'] == 0.2


@pytest.mark.asyncio
async def test_runs_beside_openai_and_another_instance() -> None:
    """Each instance has its own namespace, so OpenAI() and two compatible servers coexist."""
    router_server, local_server = FakeServer(), FakeServer()
    ai = Genkit(
        plugins=[
            OpenAI(api_key='sk-openai'),
            _plugin(router_server, name='router', api_key='sk-router'),
            _plugin(local_server, name='local'),
        ]
    )

    await ai.generate(model='router/openai/gpt-4o', prompt='hi')
    await ai.generate(model='local/qwen3-8b', prompt='hi')

    assert router_server.body()['model'] == 'openai/gpt-4o'
    assert local_server.body()['model'] == 'qwen3-8b'
    assert await ai.lookup_model('openai/gpt-4o') is not None


@pytest.mark.asyncio
async def test_registers_no_built_in_catalog() -> None:
    """No OpenAI models show up for another server: init registers nothing."""
    assert await _plugin(FakeServer(), api_key='k').init() == []


@pytest.mark.asyncio
async def test_list_actions_lists_the_servers_models_without_openai_filters() -> None:
    """The Dev UI lists /models under the plugin's name; embed ids as embedders; -pro ids aren't dropped."""
    server = FakeServer(model_ids=['google/gemini-2.5-pro', 'openai/gpt-4o', 'nomic/nomic-embed-text', ''])
    router = _plugin(server, api_key='k')

    actions = await router.list_actions()
    again = await router.list_actions()

    assert [(a.name, a.kind) for a in actions] == [
        ('router/google/gemini-2.5-pro', ActionKind.MODEL),
        ('router/openai/gpt-4o', ActionKind.MODEL),
        ('router/nomic/nomic-embed-text', ActionKind.EMBEDDER),
    ]
    assert again is actions


@pytest.mark.asyncio
async def test_list_actions_on_a_server_without_models_lists_nothing_and_retries() -> None:
    """A 404 from /models lists nothing instead of raising, and isn't cached."""
    server = FakeServer(model_ids=None)
    router = _plugin(server, api_key='k')

    assert await router.list_actions() == []
    assert await router.list_actions() == []
    assert len([r for r in server.requests if r.url.path.endswith('/models')]) == 2


@pytest.mark.asyncio
async def test_no_key_never_sends_openai_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A keyless local server never gets OPENAI_API_KEY, even when it's set."""
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-openai-secret')
    server = FakeServer()
    ai = Genkit(plugins=[_plugin(server, name='local')])

    await ai.generate(model='local/qwen3-8b', prompt='hi')

    assert 'sk-openai-secret' not in (server.auth() or '')


@pytest.mark.asyncio
async def test_async_api_key_is_awaited_before_each_request() -> None:
    """A token function runs before every call, so an expiring token stays fresh."""
    tokens = iter(['tok-1', 'tok-2'])

    async def token() -> str:
        return next(tokens)

    server = FakeServer()
    ai = Genkit(plugins=[_plugin(server, api_key=token)])

    await ai.generate(model='router/meta/llama-3.3-70b-instruct-maas', prompt='hi')
    await ai.generate(model='router/meta/llama-3.3-70b-instruct-maas', prompt='hi')

    assert [server.auth(0), server.auth(1)] == ['Bearer tok-1', 'Bearer tok-2']


@pytest.mark.asyncio
async def test_secrets_key_replaces_the_plugin_key_for_that_call() -> None:
    """`context={'secrets': {'api_key': ...}}` authenticates one call; the next goes back to the plugin key."""
    server = FakeServer()
    ai = Genkit(plugins=[_plugin(server, api_key='sk-plugin')])

    await ai.generate(model='router/x', prompt='hi', context={'secrets': {'api_key': 'sk-tenant'}})
    await ai.generate(model='router/x', prompt='hi')

    assert [server.auth(0), server.auth(1)] == ['Bearer sk-tenant', 'Bearer sk-plugin']


@pytest.mark.asyncio
async def test_embed_sends_the_server_id_and_dimensions() -> None:
    """`ai.embed(embedder='router/<id>')` resolves by kind, with the id and dimensions sent as given."""
    server = FakeServer()
    ai = Genkit(plugins=[_plugin(server, api_key='k')])

    result = await ai.embed(
        embedder='router/nomic/nomic-embed-text', content='Mushroom Risotto', config={'dimensions': 2}
    )

    assert result[0].embedding == [0.1, 0.2]
    assert server.body()['model'] == 'nomic/nomic-embed-text'
    assert server.body()['dimensions'] == 2
    assert str(server.requests[-1].url) == f'{BASE_URL}/embeddings'


@pytest.mark.parametrize('bad_name', ['', 'open/router', 'router:v1', 'open router', 'router\t', 'router\x00'])
def test_name_must_be_a_single_segment(bad_name: str) -> None:
    """The name is the namespace, so it can't be empty or contain '/', ':', whitespace, or control chars."""
    with pytest.raises(ValueError, match='non-empty string without'):
        OpenAICompatible(name=bad_name, base_url=BASE_URL)


@pytest.mark.parametrize('bad_url', ['', '   ', cast(Any, None)])
def test_base_url_is_required(bad_url: Any) -> None:  # noqa: ANN401
    """Without a server there's nothing to be compatible with; OpenAI() is for OpenAI's API."""
    with pytest.raises(ValueError, match='needs base_url'):
        OpenAICompatible(name='router', base_url=bad_url)


def test_api_key_rejects_invalid_type() -> None:
    """A non-string, non-callable api_key fails on the constructor line."""
    with pytest.raises(TypeError, match='api_key must be a string, an async callable, or None'):
        OpenAICompatible(name='router', base_url=BASE_URL, api_key=cast(Any, 123))


def test_unknown_client_option_names_this_plugin() -> None:
    """A bad client_options key fails on the constructor line, naming OpenAICompatible."""
    with pytest.raises(TypeError, match="OpenAICompatible got an unexpected client_options key 'region'"):
        OpenAICompatible(name='router', base_url=BASE_URL, client_options={'region': 'us'})


@pytest.mark.parametrize('bad_id', ['', '   '])
def test_model_ref_rejects_an_empty_name(bad_id: str) -> None:
    """An empty or blank id would mint an unusable ref."""
    router = OpenAICompatible(name='router', base_url=BASE_URL)
    with pytest.raises(GenkitError, match='model name must be a non-empty string'):
        router.model(bad_id)


def test_model_ref_never_strips_plugin_prefix() -> None:
    """Providers like OpenRouter have ids starting with their own name (e.g. openrouter/auto)."""
    openrouter = OpenAICompatible(name='openrouter', base_url=BASE_URL)
    assert openrouter.model('openrouter/auto').name == 'openrouter/openrouter/auto'


@pytest.mark.asyncio
async def test_ambient_openai_env_vars_and_explicit_none_key_never_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    """OPENAI_API_KEY, OPENAI_ORG_ID, and OPENAI_PROJECT_ID never go out, even with client_options={'api_key': None}."""
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-openai-secret')
    monkeypatch.setenv('OPENAI_ORG_ID', 'org-openai-secret')
    monkeypatch.setenv('OPENAI_PROJECT_ID', 'proj-openai-secret')
    server = FakeServer()
    ai = Genkit(plugins=[_plugin(server, name='local', client_options={'api_key': None})])

    await ai.generate(model='local/qwen3-8b', prompt='hi')

    headers = server.requests[-1].headers
    assert 'sk-openai-secret' not in (headers.get('authorization') or '')
    assert 'openai-organization' not in headers
    assert 'openai-project' not in headers


@pytest.mark.asyncio
async def test_explicit_organization_and_project_are_sent_on_plugin_calls_but_stripped_for_tenant_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit org/project go out on plugin calls, and are stripped when a tenant brings context.secrets."""
    monkeypatch.setenv('OPENAI_ORG_ID', 'org-env')
    monkeypatch.setenv('OPENAI_PROJECT_ID', 'proj-env')
    server = FakeServer()
    router = _plugin(
        server,
        api_key='sk-plugin',
        client_options={
            'organization': 'org-explicit',
            'project': 'proj-explicit',
            'default_headers': {
                'X-Trace': 'keep-me',
                'OpenAI-Organization': 'org-hdr',
                'OpenAI-Project': 'proj-hdr',
            },
        },
    )
    ai = Genkit(plugins=[router])

    await ai.generate(model='router/x', prompt='plugin call')
    await ai.generate(model='router/x', prompt='tenant call', context={'secrets': {'api_key': 'sk-tenant'}})

    assert server.requests[0].headers.get('openai-organization') == 'org-hdr'
    assert server.requests[0].headers.get('openai-project') == 'proj-hdr'
    assert server.requests[0].headers.get('x-trace') == 'keep-me'

    tenant_headers = server.requests[1].headers
    assert tenant_headers.get('authorization') == 'Bearer sk-tenant'
    assert tenant_headers.get('x-trace') == 'keep-me'
    assert 'openai-organization' not in tenant_headers
    assert 'openai-project' not in tenant_headers


@pytest.mark.asyncio
async def test_secrets_key_refuses_pinned_authorization_header() -> None:
    """A pinned Authorization header would override context.secrets, so tenant calls fail before sending."""
    server = FakeServer()
    router = _plugin(server, api_key='sk-plugin', client_options={'default_headers': {'Authorization': 'Bearer pin'}})
    ai = Genkit(plugins=[router])

    res = await ai.generate(model='router/x', prompt='hi', context={'secrets': {'api_key': 'sk-tenant'}})

    assert res.error is not None
    assert res.error.status == 'FAILED_PRECONDITION'
    assert 'Authorization' in res.error.message
    assert server.requests == []


@pytest.mark.asyncio
async def test_embed_uses_secrets_key_and_refuses_pinned_authorization() -> None:
    """`ai.embed` honors context.secrets and enforces the same Authorization guard as generate."""
    server = FakeServer()
    ai = Genkit(plugins=[_plugin(server, api_key='sk-plugin')])

    await ai.embed(embedder='router/embed-1', content='hello', context={'secrets': {'api_key': 'sk-tenant'}})
    assert server.auth() == 'Bearer sk-tenant'

    pinned_server = FakeServer()
    pinned_ai = Genkit(
        plugins=[
            _plugin(
                pinned_server,
                api_key='sk-plugin',
                client_options={'default_headers': {'authorization': 'Bearer pin'}},
            )
        ]
    )
    with pytest.raises(GenkitError) as exc_info:
        await pinned_ai.embed(embedder='router/embed-1', content='hello', context={'secrets': {'api_key': 'sk-tenant'}})
    assert exc_info.value.status == 'FAILED_PRECONDITION'
    assert pinned_server.requests == []


@pytest.mark.asyncio
async def test_resolved_model_declares_chat_capabilities_without_constrained_schema() -> None:
    """Resolved models advertise tools, media, systemRole, and json output for the Dev UI without constrained."""
    router = _plugin(FakeServer(), api_key='k')
    action = await router.resolve(ActionKind.MODEL, 'meta-llama/llama-3.3-70b-instruct')

    assert action is not None
    assert action.metadata is not None
    supports = cast(dict[str, Any], action.metadata['model'])['supports']
    assert supports == {
        'multiturn': True,
        'media': True,
        'tools': True,
        'toolChoice': True,
        'systemRole': True,
        'output': ['json', 'text'],
    }
    assert 'constrained' not in supports


@pytest.mark.asyncio
async def test_list_actions_handles_mixed_case_embedders_and_deduplicates() -> None:
    """Embedder matching is case-insensitive, and duplicate ids keep first-seen order."""
    server = FakeServer(
        model_ids=[
            'Qwen/Qwen3-Embedding-8B',
            'nvidia/NV-Embed-v2',
            'openai/gpt-4o',
            'openai/gpt-4o',
            'Qwen/Qwen3-Embedding-8B',
        ]
    )
    router = _plugin(server, api_key='k')

    actions = await router.list_actions()

    assert [(a.name, a.kind) for a in actions] == [
        ('router/Qwen/Qwen3-Embedding-8B', ActionKind.EMBEDDER),
        ('router/nvidia/NV-Embed-v2', ActionKind.EMBEDDER),
        ('router/openai/gpt-4o', ActionKind.MODEL),
    ]


@pytest.mark.parametrize(
    'models_response',
    [
        httpx.Response(200, text='<html>login</html>', headers={'content-type': 'text/html'}),
        httpx.Response(200, json={}),
        httpx.Response(200, json={'object': 'list', 'data': None}),
        httpx.Response(200, json=['not', 'a', 'page']),
    ],
    ids=['html-200', 'empty-object', 'null-data', 'json-array'],
)
@pytest.mark.asyncio
async def test_list_actions_survives_malformed_200_payloads(models_response: httpx.Response) -> None:
    """A non-standard 200 /models body logs and returns [] instead of crashing, and isn't cached."""
    server = FakeServer(models_response=models_response)
    router = _plugin(server, api_key='k')

    assert await router.list_actions() == []
    assert await router.list_actions() == []
    assert len(server.requests) == 2


@pytest.mark.asyncio
async def test_generate_supports_tools_structured_output_streaming_and_error_mapping() -> None:
    """Core model flows (tools, structured output, streaming, HTTP error mapping) work end to end."""
    tool_calls = 0

    def tool_chat(body: dict[str, Any]) -> httpx.Response:
        nonlocal tool_calls
        tool_calls += 1
        if tool_calls == 1:
            assert body['tools'][0]['function']['name'] == 'get_special'
            return httpx.Response(
                200,
                json={
                    'id': 'chatcmpl-t1',
                    'object': 'chat.completion',
                    'created': 0,
                    'model': body['model'],
                    'choices': [
                        {
                            'index': 0,
                            'message': {
                                'role': 'assistant',
                                'content': None,
                                'tool_calls': [
                                    {
                                        'id': 'call_1',
                                        'type': 'function',
                                        'function': {'name': 'get_special', 'arguments': '{}'},
                                    }
                                ],
                            },
                            'finish_reason': 'tool_calls',
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                'id': 'chatcmpl-t2',
                'object': 'chat.completion',
                'created': 0,
                'model': body['model'],
                'choices': [
                    {
                        'index': 0,
                        'message': {'role': 'assistant', 'content': 'Special is Risotto'},
                        'finish_reason': 'stop',
                    }
                ],
            },
        )

    tool_server = FakeServer(chat_handler=tool_chat)
    tool_ai = Genkit(plugins=[_plugin(tool_server, api_key='k')])

    @tool_ai.tool()
    async def get_special() -> str:
        """Return today's special."""
        return 'Risotto'

    tool_res = await tool_ai.generate(model='router/x', prompt='What is the special?', tools=['get_special'])
    assert tool_res.text == 'Special is Risotto'
    assert tool_calls == 2

    class Dish(BaseModel):
        name: str

    json_server = FakeServer(
        chat_handler=lambda body: httpx.Response(
            200,
            json={
                'id': 'chatcmpl-j1',
                'object': 'chat.completion',
                'created': 0,
                'model': body['model'],
                'choices': [
                    {
                        'index': 0,
                        'message': {'role': 'assistant', 'content': '{"name": "Risotto"}'},
                        'finish_reason': 'stop',
                    }
                ],
            },
        )
    )
    json_ai = Genkit(plugins=[_plugin(json_server, api_key='k')])
    json_res = await json_ai.generate(model='router/x', prompt='Dish', output_schema=Dish)
    assert json_res.output == Dish(name='Risotto')

    sse_payload = (
        'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","created":0,"model":"x",'
        '"choices":[{"index":0,"delta":{"role":"assistant","content":"Rise "},"finish_reason":null}]}\n\n'
        'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","created":0,"model":"x",'
        '"choices":[{"index":0,"delta":{"content":"& Shine"},"finish_reason":"stop"}]}\n\n'
        'data: [DONE]\n\n'
    )
    stream_server = FakeServer(
        chat_handler=lambda _body: httpx.Response(
            200, content=sse_payload, headers={'content-type': 'text/event-stream'}
        )
    )
    stream_ai = Genkit(plugins=[_plugin(stream_server, api_key='k')])
    stream = stream_ai.generate_stream(model='router/x', prompt='hi')
    texts = [chunk.text async for chunk in stream]
    final_res = await stream.response
    assert ''.join(texts) == 'Rise & Shine'
    assert final_res.text == 'Rise & Shine'

    err_server = FakeServer(
        chat_handler=lambda _body: httpx.Response(429, json={'error': {'message': 'Rate limit', 'type': 'rate_limit'}})
    )
    err_ai = Genkit(plugins=[_plugin(err_server, api_key='k', client_options={'max_retries': 0})])
    err_res = await err_ai.generate(model='router/x', prompt='hi')
    assert err_res.error is not None
    assert err_res.error.status == 'RESOURCE_EXHAUSTED'


@pytest.mark.asyncio
async def test_mistral_host_gets_mistrals_embedding_field_name() -> None:
    """Pointed at Mistral's own host, dimensions go out as output_dimension, which Mistral requires."""
    server = FakeServer()
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(server.handler))
    gateway = OpenAICompatible(
        name='mistral-direct',
        base_url='https://api.mistral.ai/v1',
        api_key='k',
        client_options={'http_client': http_client},
    )
    ai = Genkit(plugins=[gateway])

    await ai.embed(embedder='mistral-direct/mistral-embed', content='Mushroom Risotto', config={'dimensions': 2})

    assert server.body()['output_dimension'] == 2
    assert 'dimensions' not in server.body()
