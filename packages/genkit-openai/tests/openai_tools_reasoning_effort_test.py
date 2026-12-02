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


"""Function tools on Chat Completions reasoning models that accept them only with reasoning_effort='none'."""

import json
from typing import Any

import httpx
import pytest
from genkit_openai import OpenAI, OpenAICompatible

from genkit import FinishReason, Genkit

_ANSWER = {
    'id': 'chatcmpl-1',
    'object': 'chat.completion',
    'created': 0,
    'model': 'x',
    'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'Sunny.'}}],
    'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
}


def _genkit(bodies: list[dict[str, Any]], *, compatible: bool = False) -> Genkit:
    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=_ANSWER)

    options = {'http_client': httpx.AsyncClient(transport=httpx.MockTransport(handler)), 'max_retries': 0}
    plugin = (
        OpenAICompatible(name='gw', base_url='https://gw.example.com/v1', api_key='k', client_options=options)
        if compatible
        else OpenAI(api_key='sk-plugin', client_options=options)
    )
    ai = Genkit(plugins=[plugin])

    @ai.tool(name='get_weather')
    async def get_weather(city: str) -> str:
        return f'{city}: sunny'

    return ai


@pytest.mark.asyncio
@pytest.mark.parametrize('model', ['gpt-5.6-sol', 'gpt-5.6-luna', 'gpt-6-sol', 'gpt-6.1-terra', 'gpt-6-sol-2026-03-01'])
@pytest.mark.parametrize('config', [None, {'reasoning_effort': 'low'}, {'extra': {'reasoning_effort': 'high'}}])
async def test_tools_without_none_effort_fail_locally(model: str, config: dict[str, Any] | None) -> None:
    """Tools without reasoning_effort='none' fail with INVALID_ARGUMENT before any request goes out."""
    bodies: list[dict[str, Any]] = []
    ai = _genkit(bodies)

    response = await ai.generate(
        model=f'openai/{model}', prompt='Weather in Paris?', tools=['get_weather'], config=config
    )

    assert response.finish_reason == FinishReason.FAILED
    assert response.error.status == 'INVALID_ARGUMENT'
    assert "reasoning_effort='none'" in str(response.finish_message)
    assert bodies == []


@pytest.mark.asyncio
@pytest.mark.parametrize('config', [{'reasoning_effort': 'none'}, {'extra': {'reasoning_effort': 'none'}}])
async def test_tools_with_none_effort_are_sent(config: dict[str, Any]) -> None:
    """reasoning_effort='none' in config or extra lets the request through."""
    bodies: list[dict[str, Any]] = []
    ai = _genkit(bodies)

    await ai.generate(model='openai/gpt-6-sol', prompt='Weather in Paris?', tools=['get_weather'], config=config)

    assert [t['function']['name'] for t in bodies[0]['tools']] == ['get_weather']
    assert bodies[0]['reasoning_effort'] == 'none'


@pytest.mark.asyncio
async def test_extra_overrides_config_effort() -> None:
    """extra replaces the top-level field on the wire, so extra decides."""
    bodies: list[dict[str, Any]] = []
    ai = _genkit(bodies)

    response = await ai.generate(
        model='openai/gpt-6-sol',
        prompt='Weather in Paris?',
        tools=['get_weather'],
        config={'reasoning_effort': 'none', 'extra': {'reasoning_effort': 'high'}},
    )

    assert response.finish_reason == FinishReason.FAILED
    assert bodies == []


@pytest.mark.asyncio
async def test_no_tools_no_check() -> None:
    """Without tools the request goes out untouched."""
    bodies: list[dict[str, Any]] = []
    ai = _genkit(bodies)

    await ai.generate(model='openai/gpt-6-sol', prompt='Hi')

    assert 'tools' not in bodies[0]
    assert 'reasoning_effort' not in bodies[0]


@pytest.mark.asyncio
async def test_other_models_are_not_checked() -> None:
    """A model outside the list keeps sending tools as before."""
    bodies: list[dict[str, Any]] = []
    ai = _genkit(bodies)

    await ai.generate(model='openai/gpt-4o', prompt='Weather in Paris?', tools=['get_weather'])

    assert bodies[0]['tools']


@pytest.mark.asyncio
async def test_compatible_hosts_are_not_checked() -> None:
    """An OpenAI-compatible host may serve the same id under its own rules."""
    bodies: list[dict[str, Any]] = []
    ai = _genkit(bodies, compatible=True)

    await ai.generate(model='gw/gpt-6-sol', prompt='Weather in Paris?', tools=['get_weather'])

    assert bodies[0]['tools']
