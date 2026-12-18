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

"""Live tests of the Responses API transport against OpenAI.

Skipped unless ``OPENAI_API_KEY`` is set. Run from the repo root with:

    OPENAI_API_KEY=your-key uv run pytest packages/genkit-openai/tests/responses_live_test.py -ra -n 0
"""

import json
import os
from typing import Any, TypeVar

import httpx
import pytest
from genkit_openai import OpenAI
from pydantic import BaseModel

from genkit import FinishReason, Genkit, Message, ModelResponse, Part, Role

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not os.environ.get('OPENAI_API_KEY'), reason='OPENAI_API_KEY not found in the environment'),
]

MINI = 'gpt-5.4-mini'
NANO_PHASE = 'gpt-5.4-nano'

_T = TypeVar('_T')


class _Recorder:
    """Records the JSON bodies the plugin sends, and only the bodies."""

    def __init__(self) -> None:
        self.bodies: list[tuple[str, dict[str, Any]]] = []

    async def __call__(self, request: httpx.Request) -> None:
        if request.method == 'POST':
            self.bodies.append((request.url.path, json.loads(request.content)))

    def responses(self) -> list[dict[str, Any]]:
        return [body for path, body in self.bodies if path.endswith('/responses')]


def _app(recorder: _Recorder, **plugin_options: Any) -> Genkit:  # noqa: ANN401
    http_client = httpx.AsyncClient(event_hooks={'request': [recorder]}, timeout=120)
    ai = Genkit(plugins=[OpenAI(client_options={'http_client': http_client}, **plugin_options)])

    @ai.tool()
    async def get_weather(city: str) -> str:
        """Current weather for a city."""
        return f'{city}: 18C and sunny'

    return ai


@pytest.fixture
def recorder() -> _Recorder:
    """A fresh body recorder."""
    return _Recorder()


@pytest.fixture
def ai(recorder: _Recorder) -> Genkit:
    """Genkit with the OpenAI plugin and a get_weather tool."""
    return _app(recorder)


def _ok(response: ModelResponse[_T]) -> ModelResponse[_T]:
    assert response.finish_reason == FinishReason.STOP, response.finish_message
    return response


async def test_responses_only_model_non_streaming_and_streaming(ai: Genkit, recorder: _Recorder) -> None:
    """gpt-5.2-pro is served over /v1/responses, with and without streaming."""
    config = {'reasoningEffort': 'medium', 'maxOutputTokens': 400}
    plain = _ok(await ai.generate(model='openai/gpt-5.2-pro', prompt='Reply with the word: pho', config=config))
    streamed = ai.generate_stream(model='openai/gpt-5.2-pro', prompt='Reply with the word: pho', config=config)
    chunks = [chunk async for chunk in streamed.stream]
    final = _ok(await streamed.response)

    assert 'pho' in plain.text.lower()
    assert 'pho' in final.text.lower()
    assert chunks
    assert [path for path, _ in recorder.bodies] == ['/v1/responses', '/v1/responses']


async def test_stateless_tool_loop_replays_encrypted_reasoning(ai: Genkit, recorder: _Recorder) -> None:
    """A store:false tool loop on a reasoning model sends turn 1's encrypted reasoning back."""
    response = _ok(
        await ai.generate(
            model=OpenAI.responses_model(MINI),
            prompt='What is the weather in Paris? Use the tool.',
            tools=['get_weather'],
            config={'reasoningEffort': 'low'},
        )
    )

    assert 'sunny' in response.text.lower() or '18' in response.text
    turn_2 = recorder.responses()[1]
    assert turn_2['store'] is False
    assert any(i.get('type') == 'reasoning' and i.get('encrypted_content') for i in turn_2['input'])


async def test_required_tool_choice_loop_ends(ai: Genkit, recorder: _Recorder) -> None:
    """tool_choice='required' relaxes after the tool answers, so the loop ends."""
    _ok(
        await ai.generate(
            model=OpenAI.responses_model(MINI),
            prompt='What is the weather in Paris?',
            tools=['get_weather'],
            tool_choice='required',
            config={'reasoningEffort': 'low'},
        )
    )

    assert [b['tool_choice'] for b in recorder.responses()] == ['required', 'auto']


async def test_web_search_multi_turn(ai: Genkit, recorder: _Recorder) -> None:
    """A web_search turn returns a custom part and citations, and replays on turn 2."""
    config = {'tools': [{'type': 'web_search'}]}
    first = _ok(
        await ai.generate(
            model=OpenAI.responses_model(NANO_PHASE),
            prompt='Search the web: what is the capital of Peru?',
            tool_choice='required',
            config=config,
        )
    )
    assert first.message is not None
    assert any(p.custom == {'openai': {'type': 'web_search_call'}} for p in first.message.content)
    assert any((p.metadata or {}).get('openai', {}).get('annotations') for p in first.message.content)

    _ok(
        await ai.generate(
            model=OpenAI.responses_model(NANO_PHASE),
            messages=[*first.messages, Message(role=Role.USER, content=[Part.from_text('And its population?')])],
            config=config,
        )
    )
    assert any(i.get('type') == 'web_search_call' for i in recorder.responses()[1]['input'])


async def test_phase_and_reasoning_summary_survive_replay(ai: Genkit, recorder: _Recorder) -> None:
    """A text-only multi-turn with summaries on sends turn 1's phase back."""
    config = {'reasoningEffort': 'low', 'reasoningSummary': 'auto'}
    first = _ok(await ai.generate(model=OpenAI.responses_model(NANO_PHASE), prompt='Name a soup.', config=config))
    _ok(
        await ai.generate(
            model=OpenAI.responses_model(NANO_PHASE),
            messages=[*first.messages, Message(role=Role.USER, content=[Part.from_text('Another one?')])],
            config=config,
        )
    )

    sent = [i for i in recorder.responses()[1]['input'] if i.get('type') == 'message']
    assert sent[0]['phase'] == 'final_answer'


async def test_edited_history_is_what_is_sent(ai: Genkit, recorder: _Recorder) -> None:
    """An edited assistant text part is replayed with the edit."""
    first = _ok(
        await ai.generate(model=OpenAI.responses_model(MINI), prompt='Pick a number from 1 to 9. Reply with it only.')
    )
    history = [m.model_copy(deep=True) for m in first.messages]
    model_turn = history[-1]
    for i, part in enumerate(model_turn.content):
        if part.text is not None:
            model_turn.content[i] = part.model_copy(update={'text': '7'})
    second = _ok(
        await ai.generate(
            model=OpenAI.responses_model(MINI),
            messages=[
                *history,
                Message(role=Role.USER, content=[Part.from_text('Which number did you pick? Digit only.')]),
            ],
        )
    )

    sent = [i for i in recorder.responses()[1]['input'] if i.get('type') == 'message']
    assert sent[0]['content'][0]['text'] == '7'
    assert '7' in second.text


async def test_mixed_regime_history(ai: Genkit, recorder: _Recorder) -> None:
    """A store:true turn replays under store:false."""
    first = _ok(await ai.generate(model=OpenAI.responses_model(MINI), prompt='Name a fruit.', config={'store': True}))
    _ok(
        await ai.generate(
            model=OpenAI.responses_model(MINI),
            messages=[*first.messages, Message(role=Role.USER, content=[Part.from_text('Another?')])],
        )
    )

    assert recorder.responses()[1]['store'] is False


class Dish(BaseModel):
    """A menu dish."""

    name: str
    price: float


async def test_structured_output_object_and_scalar(ai: Genkit) -> None:
    """An object root and a scalar root both come back parsed."""
    dish = _ok(await ai.generate(model=OpenAI.responses_model(MINI), prompt='Invent a dish.', output_schema=Dish))
    number = _ok(
        await ai.generate(model=OpenAI.responses_model(MINI), prompt='How many legs has a spider?', output_schema=int)
    )

    assert isinstance(dish.output, Dish)
    assert number.output == 8


async def test_astra_tools_on_responses_and_not_on_chat(ai: Genkit, recorder: _Recorder) -> None:
    """gpt-6-astra runs a tool loop on Responses; on Chat Completions tools fail before any request."""
    _ok(
        await ai.generate(
            model=OpenAI.responses_model('gpt-6-astra'),
            prompt='What is the weather in Lima? Use the tool.',
            tools=['get_weather'],
            config={'reasoningEffort': 'low'},
        )
    )
    sent = len(recorder.bodies)

    chat = await ai.generate(model=OpenAI.gpt('gpt-6-astra'), prompt='Weather in Lima?', tools=['get_weather'])

    assert chat.error is not None
    assert chat.error.status == 'INVALID_ARGUMENT'
    assert len(recorder.bodies) == sent


async def test_plugin_transport_and_request_override(recorder: _Recorder) -> None:
    """OpenAI(transport='responses') routes to Responses; a request can route back to chat."""
    ai = _app(recorder, transport='responses')

    _ok(await ai.generate(model=OpenAI.gpt(NANO_PHASE), prompt='Say hi.'))
    _ok(await ai.generate(model=OpenAI.gpt(NANO_PHASE), prompt='Say hi.', config={'transport': 'chat_completions'}))

    assert [path for path, _ in recorder.bodies] == ['/v1/responses', '/v1/chat/completions']


async def test_previous_response_id_threading_with_tool_loop(ai: Genkit, recorder: _Recorder) -> None:
    """Turn 2 chains on turn 1's responseId, store unset, through a tool loop."""
    first = _ok(await ai.generate(model=OpenAI.responses_model(MINI), prompt='My name is Ana.', config={'store': True}))
    assert first.message is not None
    response_id = first.message.metadata['openai']['responseId']  # type: ignore[index]

    second = _ok(
        await ai.generate(
            model=OpenAI.responses_model(MINI),
            messages=[
                *first.messages,
                Message(role=Role.USER, content=[Part.from_text('Weather in Paris, and my name?')]),
            ],
            tools=['get_weather'],
            tool_choice='required',
            config={'previousResponseId': response_id, 'reasoningEffort': 'low'},
        )
    )

    threaded = recorder.responses()[1:]
    assert threaded[0]['previous_response_id'] == response_id
    assert threaded[-1]['previous_response_id'] != response_id
    assert all(b['store'] is True for b in threaded)
    assert 'ana' in second.text.lower()


async def test_prompt_only_previous_response_id_tool_loop_chains_on_each_response(
    ai: Genkit, recorder: _Recorder
) -> None:
    """With previousResponseId and a prompt only, each tool-loop turn chains on the newest response."""
    first = _ok(await ai.generate(model=OpenAI.responses_model(MINI), prompt='My name is Ana.', config={'store': True}))
    assert first.message is not None
    response_id = first.message.metadata['openai']['responseId']  # type: ignore[index]

    second = _ok(
        await ai.generate(
            model=OpenAI.responses_model(MINI),
            prompt='Use the tool for the weather in Paris, then tell me my name.',
            tools=['get_weather'],
            tool_choice='required',
            config={'previousResponseId': response_id, 'reasoningEffort': 'low'},
        )
    )

    threaded = recorder.responses()[1:]
    assert len(threaded) >= 2
    assert threaded[0]['previous_response_id'] == response_id
    assert threaded[1]['previous_response_id'] != response_id
    assert all(i.get('type') == 'function_call_output' for b in threaded[1:] for i in b['input'])
    assert 'ana' in second.text.lower()


async def test_a_store_false_turn_is_replayed_when_store_true_chains_on_the_stored_response(
    ai: Genkit, recorder: _Recorder
) -> None:
    """A store:false turn chains on a stored response; a later store:true turn chains there and resends it."""
    model = OpenAI.responses_model(NANO_PHASE)
    first = _ok(await ai.generate(model=model, prompt='My name is Ana.', config={'store': True}))
    assert first.message is not None
    response_id = first.message.metadata['openai']['responseId']  # type: ignore[index]

    second = _ok(
        await ai.generate(
            model=model,
            messages=[*first.messages, Message(role=Role.USER, content=[Part.from_text('I live in Lima.')])],
            config={'previousResponseId': response_id, 'store': False},
        )
    )
    third = _ok(
        await ai.generate(
            model=model,
            messages=[*second.messages, Message(role=Role.USER, content=[Part.from_text('Where do I live?')])],
            config={'store': True},
        )
    )

    bodies = recorder.responses()
    assert [(b.get('previous_response_id'), b['store']) for b in bodies] == [
        (None, True),
        (response_id, False),
        (response_id, True),
    ]
    assert [i.get('role') for i in bodies[2]['input'] if 'role' in i] == ['user', 'assistant', 'user']
    assert 'lima' in third.text.lower()


async def test_dual_transport_model_on_chat_is_unchanged(ai: Genkit, recorder: _Recorder) -> None:
    """gpt-5.4-nano without a transport stays on Chat Completions, tools and streaming included."""
    _ok(await ai.generate(model=OpenAI.gpt(NANO_PHASE), prompt='Weather in Paris?', tools=['get_weather']))
    streamed = ai.generate_stream(model=OpenAI.gpt(NANO_PHASE), prompt='Say hi.')
    _ = [chunk async for chunk in streamed.stream]
    _ok(await streamed.response)

    assert {path for path, _ in recorder.bodies} == {'/v1/chat/completions'}


async def test_chat_rejects_responses_only_field_before_sending(ai: Genkit, recorder: _Recorder) -> None:
    """A Responses-only field on Chat Completions is INVALID_ARGUMENT and costs nothing."""
    response = await ai.generate(model=OpenAI.gpt(NANO_PHASE), prompt='hi', config={'reasoningSummary': 'auto'})

    assert response.error is not None
    assert response.error.status == 'INVALID_ARGUMENT'
    assert recorder.bodies == []


async def test_top_logprobs_come_back(ai: Genkit) -> None:
    """topLogprobs returns logprobs on the reply's output text."""
    response = _ok(
        await ai.generate(
            model=OpenAI.responses_model(NANO_PHASE),
            prompt='Say hi.',
            config={'topLogprobs': 2, 'reasoningEffort': 'none', 'maxOutputTokens': 64},
        )
    )

    raw = response.raw
    assert isinstance(raw, dict)
    texts = [c for item in raw['output'] if item['type'] == 'message' for c in item['content']]
    assert texts
    assert all(c['logprobs'] for c in texts)
