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

"""The /v1/responses request body ai.generate sends."""

from typing import Any, Generic, TypeVar

import pytest
from genkit_openai import OpenAI, OpenAIConfig
from genkit_openai._models._responses import CHAT_ONLY_FIELDS, REFUSED_CHAT_FIELDS
from genkit_openai._models._transport import RESPONSES_ONLY_FIELDS
from pydantic import BaseModel
from responses_fakes import ResponsesServer, function_call, message, reasoning, response

from genkit import (
    FinishReason,
    Genkit,
    GenkitError,
    Media,
    Message,
    ModelResponse,
    MultipartToolResponse,
    Part,
    Role,
)

MODEL = OpenAI.responses_model('gpt-5-nano')

T = TypeVar('T')


def _failed(result: ModelResponse, status: str) -> str:
    assert result.finish_reason == FinishReason.FAILED
    assert result.error is not None
    assert result.error.status == status
    return str(result.finish_message)


def _with_tools(server: ResponsesServer) -> Genkit:
    ai = server.genkit()

    @ai.tool()
    async def lookup_menu(dish: str) -> str:
        """Look up a dish."""
        return f'{dish}: in stock'

    class Order(BaseModel):
        dish: str
        qty: int

    @ai.tool()
    async def place_order(order: Order) -> str:
        """Place an order."""
        return 'ok'

    return ai


@pytest.mark.asyncio
async def test_minimal_body() -> None:
    """store defaults to false with encrypted reasoning asked for, and the transport is never sent."""
    server = ResponsesServer()

    await server.genkit().generate(model=MODEL, prompt='hi')

    assert server.bodies[0] == {
        'model': 'gpt-5-nano',
        'input': [{'role': 'user', 'content': [{'type': 'input_text', 'text': 'hi'}]}],
        'store': False,
        'include': ['reasoning.encrypted_content'],
    }


@pytest.mark.asyncio
async def test_store_explicit_value_is_sent() -> None:
    """An explicit store wins over the default."""
    server = ResponsesServer()

    await server.genkit().generate(model=MODEL, prompt='hi', config={'store': True})

    assert server.bodies[0]['store'] is True


@pytest.mark.parametrize(
    'config',
    [
        {'previousResponseId': ''},
        {'previousResponseId': '', 'store': False},
        {'tools': []},
        {'tools': None},
    ],
)
@pytest.mark.asyncio
async def test_empty_previous_response_id_and_tools_are_unset(config: dict[str, Any]) -> None:
    """An empty previous_response_id or tools does not chain, store or send tools; history is sent whole."""
    server = ResponsesServer()

    await server.genkit().generate(
        model=MODEL,
        messages=[
            Message(role=Role.USER, content=[Part.from_text('one')]),
            Message(
                role=Role.MODEL,
                content=[Part.from_text('1')],
                metadata={'openai': {'responseId': 'resp_1', 'stored': True}},
            ),
            Message(role=Role.USER, content=[Part.from_text('two')]),
        ],
        config=config,
    )

    body = server.bodies[0]
    assert body['store'] is False
    assert 'previous_response_id' not in body
    assert 'tools' not in body
    assert [item['role'] for item in body['input']] == ['user', 'assistant', 'user']


@pytest.mark.parametrize(
    ('config', 'reasoning'),
    [
        ({'reasoningSummary': ''}, None),
        ({'reasoningSummary': None}, None),
        ({'reasoningSummary': '', 'reasoningEffort': 'low'}, {'effort': 'low'}),
    ],
)
@pytest.mark.asyncio
async def test_empty_reasoning_summary_is_unset(config: dict[str, Any], reasoning: dict[str, str] | None) -> None:
    """An empty reasoning_summary sends no reasoning.summary."""
    server = ResponsesServer()

    await server.genkit().generate(model=MODEL, prompt='hi', config=config)

    assert server.bodies[0].get('reasoning') == reasoning


@pytest.mark.parametrize('config', [{'previousResponseId': []}, {'tools': ''}])
@pytest.mark.asyncio
async def test_wrong_typed_empty_previous_response_id_and_tools_are_rejected(config: dict[str, Any]) -> None:
    """Only an empty value of the field's own type counts as unset."""
    server = ResponsesServer()

    with pytest.raises(GenkitError) as error:
        await server.genkit().generate(model=MODEL, prompt='hi', config=config)

    assert error.value.status == 'INVALID_ARGUMENT'
    assert server.requests == []


@pytest.mark.asyncio
async def test_a_null_extra_include_is_unset() -> None:
    """An extra include of None is never sent as null."""
    server = ResponsesServer()

    await server.genkit().generate(model=MODEL, prompt='hi', config={'store': True, 'extra': {'include': None}})

    assert 'include' not in server.bodies[0]


@pytest.mark.asyncio
async def test_system_messages() -> None:
    """Leading system text goes to instructions, joined with extra instructions; a later one is a developer item."""
    server = ResponsesServer()

    await server.genkit().generate(
        model=MODEL,
        messages=[
            Message(role=Role.SYSTEM, content=[Part.from_text('Be brief.')]),
            Message(role=Role.USER, content=[Part.from_text('hi')]),
            Message(role=Role.SYSTEM, content=[Part.from_text('Answer in French.')]),
        ],
        config={'extra': {'instructions': 'Use metric units.'}},
    )

    body = server.bodies[0]
    assert body['instructions'] == 'Be brief.\n\nUse metric units.'
    assert body['input'][1] == {'role': 'developer', 'content': 'Answer in French.'}


@pytest.mark.asyncio
async def test_max_reasoning_effort_is_sent() -> None:
    """reasoning_effort='max' goes out as reasoning.effort, for the model to take or refuse."""
    server = ResponsesServer()

    await server.genkit().generate(model=MODEL, prompt='hi', config={'reasoningEffort': 'max'})

    assert server.bodies[0]['reasoning'] == {'effort': 'max'}


@pytest.mark.asyncio
async def test_declared_fields_map_to_the_wire() -> None:
    """Forwarded fields keep their names; zero sampling values are sent; reasoning and text compose over extra."""
    server = ResponsesServer()

    await server.genkit().generate(
        model=MODEL,
        prompt='hi',
        config={
            'temperature': 0,
            'topP': 0,
            'maxOutputTokens': 64,
            'parallelToolCalls': False,
            'metadata': {'order': '42'},
            'serviceTier': 'flex',
            'safetyIdentifier': 'user-1',
            'promptCacheKey': 'menu',
            'promptCacheRetention': '24h',
            'topLogprobs': 2,
            'reasoningEffort': 'low',
            'reasoningSummary': 'auto',
            'verbosity': 'low',
            'extra': {
                'reasoning': {'effort': 'high', 'context': 'all_turns'},
                'text': {'other': 1},
                'truncation': 'auto',
            },
        },
    )

    body = server.bodies[0]
    assert {k: v for k, v in body.items() if k not in ('model', 'input', 'store')} == {
        'temperature': 0,
        'top_p': 0,
        'max_output_tokens': 64,
        'parallel_tool_calls': False,
        'metadata': {'order': '42'},
        'service_tier': 'flex',
        'safety_identifier': 'user-1',
        'prompt_cache_key': 'menu',
        'prompt_cache_retention': '24h',
        'top_logprobs': 2,
        'include': ['message.output_text.logprobs', 'reasoning.encrypted_content'],
        'reasoning': {'effort': 'low', 'summary': 'auto', 'context': 'all_turns'},
        'text': {'verbosity': 'low', 'other': 1},
        'truncation': 'auto',
    }


@pytest.mark.asyncio
async def test_chat_only_fields_are_not_sent() -> None:
    """Chat-only fields are dropped, and n=1, empty stopSequences and text-only modalities pass."""
    server = ResponsesServer()

    await server.genkit().generate(
        model=MODEL,
        prompt='hi',
        config={
            'n': 1,
            'frequencyPenalty': 0.5,
            'presencePenalty': 0.5,
            'logitBias': {'1': 1},
            'logprobs': True,
            'stopSequences': [],
            'modalities': ['text'],
            'topK': 3,
        },
    )

    assert set(server.bodies[0]) == {'model', 'input', 'store', 'include'}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('config', 'message'),
    [
        ({'stopSequences': ['END']}, "stopSequences can't be sent to the Responses API"),
        ({'n': 2}, "n can't be sent to the Responses API"),
        ({'seed': 7}, "seed can't be sent to the Responses API"),
        ({'seed': 7, 'stopSequences': ['END']}, "stopSequences, seed can't be sent to the Responses API"),
        ({'modalities': ['text', 'audio']}, "modalities can't be sent to the Responses API"),
        (
            {'modalities': ['text', 'audio'], 'audio': {'voice': 'alloy', 'format': 'wav'}},
            "modalities, audio can't be sent to the Responses API",
        ),
        ({'webSearchOptions': {}}, "webSearchOptions can't be sent to the Responses API"),
        (
            {'responseFormat': {'type': 'json_object'}},
            "responseFormat can't be sent to the Responses API; call generate() with "
            "output_format='json' instead, plus an output_schema for a fixed shape",
        ),
    ],
)
async def test_chat_fields_that_change_the_output_are_refused(config: dict[str, Any], message: str) -> None:
    """Fields that change the reply, such as stopSequences or modalities, fail by name instead of being dropped."""
    server = ResponsesServer()

    result = await server.genkit().generate(model=MODEL, prompt='hi', config=config)

    assert message in _failed(result, 'INVALID_ARGUMENT')
    assert server.requests == []


def test_every_config_field_has_a_responses_rule() -> None:
    """A new OpenAIConfig field must be mapped, forwarded or dropped on purpose."""
    handled = {
        *CHAT_ONLY_FIELDS,
        *REFUSED_CHAT_FIELDS,
        *RESPONSES_ONLY_FIELDS,
        'model',
        'version',
        'extra',
        'stream',
        'store',
        'transport',
        'reasoning_effort',
        'verbosity',
        'temperature',
        'top_p',
        'max_output_tokens',
        'parallel_tool_calls',
        'metadata',
        'service_tier',
        'safety_identifier',
        'prompt_cache_key',
        'prompt_cache_retention',
        'top_logprobs',
    }
    assert set(OpenAIConfig.model_fields) == handled


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'config',
    [
        {'stream': True},
        {'extra': {'stream': True}},
        {'extra': {'background': True}},
        {'extra': {'tools': []}},
        {'extra': {'previous_response_id': 'resp_1'}},
        {'extra': {'store': True}},
        {'extra': {'text': {'format': {'type': 'text'}}}},
        {'extra': {'instructions': 1}},
        {'extra': {'reasoning': 1}},
        {'extra': {'reasoning': ['ab']}},
        {'extra': {'text': 'low'}},
        {'extra': {'include': 'reasoning.encrypted_content'}},
    ],
)
async def test_rejected_config(config: dict[str, Any]) -> None:
    """Settings Genkit builds itself, or the Responses API lacks, fail before anything is sent."""
    server = ResponsesServer()

    result = await server.genkit().generate(model=MODEL, prompt='hi', config=config)

    _failed(result, 'INVALID_ARGUMENT')
    assert server.requests == []


@pytest.mark.asyncio
async def test_a_tool_without_input_sends_an_empty_strict_object() -> None:
    """Strict mode takes only an object schema, so a tool with no input sends one with no properties."""
    server = ResponsesServer()
    ai = server.genkit()

    @ai.tool()
    async def get_time() -> str:
        """Tell the time."""
        return 'noon'

    await ai.generate(model=MODEL, prompt='hi', tools=['get_time'])

    assert server.bodies[0]['tools'][0]['parameters'] == {
        'type': 'object',
        'properties': {},
        'required': [],
        'additionalProperties': False,
    }
    assert server.bodies[0]['tools'][0]['strict'] is True


@pytest.mark.asyncio
async def test_tools_are_flat_strict_functions_then_builtins() -> None:
    """Genkit tools go first as strict flat functions (a scalar input wrapped), then config tools."""
    server = ResponsesServer()
    ai = _with_tools(server)

    await ai.generate(
        model=MODEL,
        prompt='hi',
        tools=['lookup_menu', 'place_order'],
        config={'tools': [{'type': 'web_search'}]},
    )

    tools = server.bodies[0]['tools']
    assert tools[0] == {
        'type': 'function',
        'name': 'lookup_menu',
        'description': 'Look up a dish.',
        'parameters': {
            'type': 'object',
            'properties': {'input': {'type': 'string'}},
            'required': ['input'],
            'additionalProperties': False,
        },
        'strict': True,
    }
    assert tools[1]['name'] == 'place_order'
    assert tools[1]['strict'] is True
    assert tools[1]['parameters']['additionalProperties'] is False
    assert tools[2] == {'type': 'web_search'}
    assert 'tool_choice' not in server.bodies[0]


@pytest.mark.asyncio
@pytest.mark.parametrize('tool_choice', ['auto', 'required', 'none'])
async def test_tool_choice_sent_only_with_tools(tool_choice: Any) -> None:  # noqa: ANN401
    """tool_choice goes out with Genkit or built-in tools, and not without tools."""
    server = ResponsesServer()
    ai = _with_tools(server)

    await ai.generate(model=MODEL, prompt='hi', tool_choice=tool_choice, config={'tools': [{'type': 'web_search'}]})
    await ai.generate(model=MODEL, prompt='hi', tool_choice=tool_choice)

    assert server.bodies[0]['tool_choice'] == tool_choice
    assert 'tool_choice' not in server.bodies[1]


@pytest.mark.asyncio
async def test_required_tool_choice_relaxes_after_a_tool_response() -> None:
    """'required' is sent on the first turn and 'auto' once the tool has answered, so the loop ends."""
    server = ResponsesServer(
        response([function_call('lookup_menu', {'input': 'pho'})]),
        response([message('The pho is in stock.')]),
    )
    ai = _with_tools(server)

    result = await ai.generate(
        model=MODEL, prompt='Is the pho in stock?', tools=['lookup_menu'], tool_choice='required'
    )

    assert result.text == 'The pho is in stock.'
    assert [b['tool_choice'] for b in server.bodies] == ['required', 'auto']
    second = server.bodies[1]['input']
    assert second[1] == {
        'id': 'fc_1',
        'type': 'function_call',
        'status': 'completed',
        'call_id': 'call_1',
        'name': 'lookup_menu',
        'arguments': '{"input": "pho"}',
    }
    assert second[2] == {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'pho: in stock'}


@pytest.mark.asyncio
async def test_a_tool_that_returns_an_object_sends_json_output() -> None:
    """A tool output that is not a string goes back as JSON text, with non-ASCII kept as is."""
    server = ResponsesServer(
        response([function_call('check_stock', {'input': 'phở'})]),
        response([message('The phở is in stock.')]),
    )
    ai = server.genkit()

    @ai.tool()
    async def check_stock(dish: str) -> dict[str, Any]:
        """Check the stock of a dish."""
        return {'dish': dish, 'in_stock': True}

    await ai.generate(model=MODEL, prompt='Is the phở in stock?', tools=['check_stock'])

    assert server.bodies[1]['input'][2] == {
        'type': 'function_call_output',
        'call_id': 'call_1',
        'output': '{"dish": "phở", "in_stock": true}',
    }


@pytest.mark.asyncio
async def test_a_tool_that_returns_none_sends_empty_output() -> None:
    """A tool with no output goes back as an empty string, not "null"."""
    server = ResponsesServer(
        response([function_call('ring_bell', {})]),
        response([message('Rung.')]),
    )
    ai = server.genkit()

    @ai.tool()
    async def ring_bell() -> None:
        """Ring the kitchen bell."""

    await ai.generate(model=MODEL, prompt='Ring the bell.', tools=['ring_bell'])

    assert server.bodies[1]['input'][2] == {'type': 'function_call_output', 'call_id': 'call_1', 'output': ''}


@pytest.mark.asyncio
async def test_a_multipart_tool_sends_its_text_and_image() -> None:
    """A multipart tool's text joins its output, and its image follows the output in a user item."""
    png = 'data:image/png;base64,iVBORw0KGgo='
    server = ResponsesServer(
        response([function_call('snap_dish', {'input': 'pho'})]),
        response([message('Looks good.')]),
    )
    ai = server.genkit()

    @ai.tool()
    async def snap_dish(dish: str) -> MultipartToolResponse:
        """Photograph a dish."""
        return MultipartToolResponse(
            output={'dish': dish},
            content=[Part.from_text('Plated.'), Part(media=Media(url=png, content_type='image/png'))],
        )

    await ai.generate(model=MODEL, prompt='Show me the pho.', tools=['snap_dish'])

    assert server.bodies[1]['input'][2:] == [
        {
            'type': 'function_call_output',
            'call_id': 'call_1',
            'output': '{"dish": "pho"}\n\nPlated.\n\n[1 media part(s) follow in the next message]',
        },
        {
            'role': 'user',
            'content': [
                {'type': 'input_text', 'text': 'Media returned by tool "snap_dish":'},
                {'type': 'input_image', 'image_url': png},
            ],
        },
    ]


class Dish(BaseModel):
    """A menu dish."""

    name: str
    price: float


@pytest.mark.asyncio
async def test_object_output_schema_is_strict_json_schema() -> None:
    """An object schema goes out as a strict text.format json_schema."""
    server = ResponsesServer(response([message('{"name": "pho", "price": 12.5}')]))

    result = await server.genkit().generate(model=MODEL, prompt='A dish', output_schema=Dish)

    text_format = server.bodies[0]['text']['format']
    assert text_format['type'] == 'json_schema'
    assert text_format['name'] == 'Dish'
    assert text_format['strict'] is True
    assert text_format['schema']['additionalProperties'] is False
    assert result.output == Dish(name='pho', price=12.5)


class Page(BaseModel, Generic[T]):
    """One page of results."""

    items: list[T]


@pytest.mark.asyncio
async def test_generic_model_title_becomes_a_valid_format_name() -> None:
    """Page[Dish] goes out as Page_Dish, since format names take only letters, digits, '_' and '-'."""
    server = ResponsesServer(response([message('{"items": []}')]))

    await server.genkit().generate(model=MODEL, prompt='Dishes', output_schema=Page[Dish])

    assert server.bodies[0]['text']['format']['name'] == 'Page_Dish'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('title', 'name'),
    [
        ('Menu item', 'Menu_item'),
        ('Dict[str, list[int]]', 'Dict_str_list_int'),
        ('order-v2_final', 'order-v2_final'),
        ('d' * 70, 'd' * 64),
        ('\u83dc\u5355', 'Response'),
        (None, 'Response'),
    ],
)
async def test_format_name_from_schema_title(title: str | None, name: str) -> None:
    """Other characters become '_', the name stops at 64 characters, and an empty result falls back."""
    server = ResponsesServer(response([message('{"dish": "pho"}')]))
    schema: dict[str, Any] = {'type': 'object', 'properties': {'dish': {'type': 'string'}}, 'required': ['dish']}
    if title is not None:
        schema['title'] = title

    await server.genkit().generate(model=MODEL, prompt='A dish', output_schema=schema)

    assert server.bodies[0]['text']['format']['name'] == name


@pytest.mark.asyncio
async def test_scalar_output_schema_is_wrapped_and_unwrapped() -> None:
    """A scalar root rides under value and the reply is unwrapped."""
    server = ResponsesServer(response([message('{"value": 42}')]))

    result = await server.genkit().generate(model=MODEL, prompt='A number', output_schema=int)

    schema = server.bodies[0]['text']['format']['schema']
    assert schema['properties']['value'] == {'type': 'integer'}
    assert result.output == 42


@pytest.mark.asyncio
async def test_text_beside_a_call_that_cannot_run_is_not_unwrapped() -> None:
    """Text beside a function call is a preamble, also when the call did not become a tool request."""
    cut = {**function_call('lookup_menu', {}), 'status': 'incomplete', 'arguments': '{"dish'}
    server = ResponsesServer(response([message('{"value": 42}'), cut], status='incomplete'))

    result = await server.genkit().generate(model=MODEL, prompt='A number', output_schema=int)

    assert result.text == '{"value": 42}'


@pytest.mark.asyncio
async def test_strict_false_reaches_text_format_only() -> None:
    """strict sets text.format.strict and is never a top-level field."""
    server = ResponsesServer(response([message('{"name": "pho", "price": 1}')]))

    await server.genkit().generate(model=MODEL, prompt='A dish', output_schema=Dish, config={'strict': False})

    body = server.bodies[0]
    assert 'strict' not in body
    assert body['text']['format']['strict'] is False
    assert 'additionalProperties' not in body['text']['format']['schema']


@pytest.mark.asyncio
@pytest.mark.parametrize('output', [{}, {'output_format': 'json'}, {'output_format': 'text'}])
async def test_strict_true_without_an_output_schema_is_refused(output: dict[str, Any]) -> None:
    """strict=True with no JSON output schema fails before anything is sent."""
    server = ResponsesServer()

    result = await server.genkit().generate(model=MODEL, prompt='hi', config={'strict': True}, **output)

    assert "strict=True needs output_format='json' and an output_schema" in _failed(result, 'INVALID_ARGUMENT')
    assert server.requests == []


@pytest.mark.asyncio
async def test_strict_false_without_an_output_schema_is_not_sent() -> None:
    """strict=False with no output schema sends no text.format."""
    server = ResponsesServer()

    await server.genkit().generate(model=MODEL, prompt='hi', config={'strict': False})

    assert 'text' not in server.bodies[0]
    assert 'strict' not in server.bodies[0]


@pytest.mark.asyncio
async def test_schema_less_json_uses_json_object() -> None:
    """output_format='json' with no schema sends json_object."""
    server = ResponsesServer(response([message('{}')]))

    await server.genkit().generate(model=MODEL, prompt='json', output_format='json')

    assert server.bodies[0]['text'] == {'format': {'type': 'json_object'}}


@pytest.mark.asyncio
async def test_user_content_kinds() -> None:
    """Text, images, files by data or URL, and data parts map to input content."""
    server = ResponsesServer()

    await server.genkit().generate(
        model=MODEL,
        messages=[
            Message(
                role=Role.USER,
                content=[
                    Part.from_text('Read these.'),
                    Part(media=Media(url='https://example.com/menu.png')),
                    Part(media=Media(url='data:image/png;base64,AAAA')),
                    Part(media=Media(url='data:application/pdf;base64,JVBE')),
                    Part(media=Media(url='https://example.com/menu.pdf', content_type='application/pdf')),
                    Part(data={'table': 4}),
                ],
            )
        ],
    )

    assert server.bodies[0]['input'][0]['content'] == [
        {'type': 'input_text', 'text': 'Read these.'},
        {'type': 'input_image', 'image_url': 'https://example.com/menu.png'},
        {'type': 'input_image', 'image_url': 'data:image/png;base64,AAAA'},
        {'type': 'input_file', 'filename': 'file.pdf', 'file_data': 'data:application/pdf;base64,JVBE'},
        {'type': 'input_file', 'file_url': 'https://example.com/menu.pdf'},
        {'type': 'input_text', 'text': '{"table": 4}'},
    ]


def _turn(text: str, response_id: str | None, *, stored: bool = True) -> Message:
    metadata = {'openai': {'responseId': response_id, 'stored': stored}} if response_id else None
    return Message(role=Role.MODEL, content=[Part.from_text(text)], metadata=metadata)


def _history() -> list[Message]:
    return [
        Message(role=Role.SYSTEM, content=[Part.from_text('Be brief.')]),
        Message(role=Role.USER, content=[Part.from_text('one')]),
        _turn('1', 'resp_old'),
        Message(role=Role.USER, content=[Part.from_text('two')]),
        _turn('2', 'resp_new'),
        Message(role=Role.USER, content=[Part.from_text('three')]),
    ]


@pytest.mark.asyncio
async def test_previous_response_id_threading() -> None:
    """From the configured id on, the newest stored model message is chained on and only later messages are sent."""
    server = ResponsesServer()

    await server.genkit().generate(model=MODEL, messages=_history(), config={'previousResponseId': 'resp_old'})

    body = server.bodies[0]
    assert body['previous_response_id'] == 'resp_new'
    assert body['store'] is True
    assert body['instructions'] == 'Be brief.'
    assert body['input'] == [{'role': 'user', 'content': [{'type': 'input_text', 'text': 'three'}]}]


@pytest.mark.asyncio
async def test_previous_response_id_with_store_false_chains_without_storing() -> None:
    """An explicit store false still chains, and asks for encrypted reasoning so the turn can be replayed."""
    server = ResponsesServer()

    await server.genkit().generate(model=MODEL, prompt='hi', config={'previousResponseId': 'resp_1', 'store': False})

    body = server.bodies[0]
    assert body['previous_response_id'] == 'resp_1'
    assert body['store'] is False
    assert body['include'] == ['reasoning.encrypted_content']


@pytest.mark.asyncio
async def test_the_turn_after_a_store_false_turn_chains_on_the_stored_response() -> None:
    """The unstored response is not a chain point, so the next turn chains on the stored one and replays it."""
    server = ResponsesServer(
        response([message('Pho is in stock.', item_id='msg_2')], response_id='resp_2', previous_response_id='resp_1'),
        response([message('Bun too.', item_id='msg_3')], response_id='resp_3', previous_response_id='resp_1'),
    )
    ai = server.genkit()
    history = [Message(role=Role.USER, content=[Part.from_text('one')]), _turn('1', 'resp_1')]

    unstored = await ai.generate(
        model=MODEL, messages=history, prompt='pho?', config={'previousResponseId': 'resp_1', 'store': False}
    )
    await ai.generate(model=MODEL, messages=unstored.messages, prompt='bun?', config={'previousResponseId': 'resp_1'})

    assert unstored.message is not None
    assert unstored.message.metadata == {
        'openai': {'responseId': 'resp_2', 'stored': False, 'previousResponseId': 'resp_1'}
    }
    body = server.bodies[1]
    assert body['previous_response_id'] == 'resp_1'
    assert body['store'] is True
    assert body['input'] == [
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'pho?'}]},
        {
            'id': 'msg_2',
            'type': 'message',
            'status': 'completed',
            'role': 'assistant',
            'content': [{'type': 'output_text', 'text': 'Pho is in stock.', 'annotations': [], 'logprobs': []}],
        },
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'bun?'}]},
    ]


@pytest.mark.asyncio
async def test_store_true_chains_on_the_newest_stored_response() -> None:
    """With store true and no previousResponseId, the newest stored model message is chained on."""
    server = ResponsesServer()
    messages = _history()
    messages[4] = _turn('2', 'resp_new', stored=False)

    await server.genkit().generate(model=MODEL, messages=messages, config={'store': True})

    body = server.bodies[0]
    assert body['previous_response_id'] == 'resp_old'
    assert body['store'] is True
    assert body['instructions'] == 'Be brief.'
    assert body['input'] == [
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'two'}]},
        {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': '2', 'annotations': []}]},
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'three'}]},
    ]


@pytest.mark.asyncio
async def test_store_true_without_a_stored_response_sends_every_message() -> None:
    """With store true and no stored model message in the history, nothing is chained on and every message is sent."""
    server = ResponsesServer()
    messages = _history()
    messages[2] = _turn('1', 'resp_old', stored=False)
    messages[4] = _turn('2', None)

    await server.genkit().generate(model=MODEL, messages=messages, config={'store': True})

    body = server.bodies[0]
    assert 'previous_response_id' not in body
    assert body['store'] is True
    assert len(body['input']) == 5


@pytest.mark.asyncio
async def test_a_store_true_tool_loop_chains_on_each_response() -> None:
    """In a stored tool loop, turn 2 chains on turn 1's response and sends only the tool output."""
    server = ResponsesServer(
        response([function_call('lookup_menu', {'input': 'pho'})], response_id='resp_a'),
        response([message('In stock.')], response_id='resp_b', previous_response_id='resp_a'),
    )
    ai = _with_tools(server)

    result = await ai.generate(model=MODEL, prompt='pho?', tools=['lookup_menu'], config={'store': True})

    assert result.text == 'In stock.'
    assert [b.get('previous_response_id') for b in server.bodies] == [None, 'resp_a']
    assert server.bodies[1]['input'] == [
        {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'pho: in stock'}
    ]


@pytest.mark.asyncio
async def test_a_configured_id_not_in_the_history_is_chained_on_with_every_message() -> None:
    """Stored model messages in the history do not replace a configured id that none of them has."""
    server = ResponsesServer()

    await server.genkit().generate(model=MODEL, messages=_history(), config={'previousResponseId': 'resp_seed'})

    body = server.bodies[0]
    assert body['previous_response_id'] == 'resp_seed'
    assert body['instructions'] == 'Be brief.'
    assert len(body['input']) == 5


@pytest.mark.asyncio
async def test_a_configured_id_on_an_unstored_message_is_chained_on() -> None:
    """The configured id wins when no stored model message comes after its message."""
    server = ResponsesServer()
    messages = _history()
    messages[4] = Message(
        role=Role.MODEL, content=[Part.from_text('2')], metadata={'openai': {'responseId': 'resp_new'}}
    )

    await server.genkit().generate(model=MODEL, messages=messages, config={'previousResponseId': 'resp_new'})

    body = server.bodies[0]
    assert body['previous_response_id'] == 'resp_new'
    assert body['input'] == [{'role': 'user', 'content': [{'type': 'input_text', 'text': 'three'}]}]


@pytest.mark.asyncio
async def test_a_system_message_after_the_chain_point_is_a_developer_item() -> None:
    """Only system messages before any other message become instructions."""
    server = ResponsesServer()

    await server.genkit().generate(
        model=MODEL,
        messages=[
            Message(role=Role.SYSTEM, content=[Part.from_text('Be brief.')]),
            Message(role=Role.USER, content=[Part.from_text('one')]),
            _turn('1', 'resp_1'),
            Message(role=Role.SYSTEM, content=[Part.from_text('Answer in French.')]),
            Message(role=Role.USER, content=[Part.from_text('two')]),
        ],
        config={'previousResponseId': 'resp_1'},
    )

    body = server.bodies[0]
    assert body['previous_response_id'] == 'resp_1'
    assert body['instructions'] == 'Be brief.'
    assert body['input'] == [
        {'role': 'developer', 'content': 'Answer in French.'},
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'two'}]},
    ]


@pytest.mark.asyncio
async def test_model_turns_after_the_chain_point_are_replayed() -> None:
    """A model message without a responseId after the chain point is sent, so its turn is not lost."""
    server = ResponsesServer()

    await server.genkit().generate(
        model=MODEL,
        messages=[
            Message(role=Role.USER, content=[Part.from_text('one')]),
            _turn('1', 'resp_1'),
            Message(role=Role.USER, content=[Part.from_text('two')]),
            _turn('2', None),
            Message(role=Role.USER, content=[Part.from_text('three')]),
        ],
        config={'previousResponseId': 'resp_1'},
    )

    body = server.bodies[0]
    assert body['previous_response_id'] == 'resp_1'
    assert body['input'] == [
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'two'}]},
        {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': '2', 'annotations': []}]},
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'three'}]},
    ]


@pytest.mark.asyncio
async def test_an_unstored_response_id_is_not_a_chain_point() -> None:
    """The newest response id is skipped when its response was not stored; the older stored one is chained on."""
    server = ResponsesServer()

    await server.genkit().generate(
        model=MODEL,
        messages=[
            Message(role=Role.USER, content=[Part.from_text('one')]),
            _turn('1', 'resp_1'),
            Message(role=Role.USER, content=[Part.from_text('two')]),
            _turn('2', 'resp_2', stored=False),
            Message(role=Role.USER, content=[Part.from_text('three')]),
        ],
        config={'previousResponseId': 'resp_1'},
    )

    body = server.bodies[0]
    assert body['previous_response_id'] == 'resp_1'
    assert [item['role'] for item in body['input']] == ['user', 'assistant', 'user']


@pytest.mark.asyncio
async def test_history_without_a_stored_response_id_is_sent_whole_on_the_config_id() -> None:
    """With no stored responseId in history, every message is sent, chained on the config value."""
    server = ResponsesServer()

    await server.genkit().generate(
        model=MODEL,
        messages=[
            Message(role=Role.USER, content=[Part.from_text('one')]),
            _turn('1', None),
            Message(role=Role.USER, content=[Part.from_text('two')]),
            _turn('2', 'resp_2', stored=False),
            Message(role=Role.USER, content=[Part.from_text('three')]),
        ],
        config={'previousResponseId': 'resp_seed'},
    )

    body = server.bodies[0]
    assert body['previous_response_id'] == 'resp_seed'
    assert len(body['input']) == 5


@pytest.mark.asyncio
async def test_openai_metadata_that_is_not_a_mapping_is_not_a_chain_point() -> None:
    """A model message whose openai metadata is not a dict is sent, and the config id is chained on."""
    server = ResponsesServer()

    await server.genkit().generate(
        model=MODEL,
        messages=[
            Message(role=Role.USER, content=[Part.from_text('one')]),
            Message(role=Role.MODEL, content=[Part.from_text('1')], metadata={'openai': 'oops'}),
            Message(role=Role.USER, content=[Part.from_text('two')]),
        ],
        config={'previousResponseId': 'resp_seed'},
    )

    body = server.bodies[0]
    assert body['previous_response_id'] == 'resp_seed'
    assert len(body['input']) == 3


@pytest.mark.asyncio
async def test_previous_response_id_without_model_message_sends_all() -> None:
    """With no model message, the config id seeds the chain and every message is sent."""
    server = ResponsesServer()

    await server.genkit().generate(model=MODEL, prompt='hi', config={'previousResponseId': 'resp_seed'})

    body = server.bodies[0]
    assert body['previous_response_id'] == 'resp_seed'
    assert len(body['input']) == 1


@pytest.mark.asyncio
async def test_threaded_tool_loop_chains_on_each_response() -> None:
    """In a tool loop, turn 2 chains on turn 1's response and sends only the tool output."""
    server = ResponsesServer(
        response([function_call('lookup_menu', {'input': 'pho'})], response_id='resp_a'),
        response([message('In stock.')], response_id='resp_b'),
    )
    ai = _with_tools(server)

    result = await ai.generate(
        model=MODEL,
        messages=[Message(role=Role.USER, content=[Part.from_text('hi')]), _turn('Hello.', 'resp_0')],
        prompt='pho?',
        tools=['lookup_menu'],
        config={'previousResponseId': 'resp_0'},
    )

    assert result.text == 'In stock.'
    assert [b['previous_response_id'] for b in server.bodies] == ['resp_0', 'resp_a']
    assert server.bodies[0]['input'] == [{'role': 'user', 'content': [{'type': 'input_text', 'text': 'pho?'}]}]
    assert server.bodies[1]['input'] == [
        {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'pho: in stock'}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('url', 'content'),
    [
        ('https://example.com/menu.pdf', {'type': 'input_file', 'file_url': 'https://example.com/menu.pdf'}),
        (
            'https://example.com/menu.pdf?sig=abc',
            {'type': 'input_file', 'file_url': 'https://example.com/menu.pdf?sig=abc'},
        ),
        ('https://example.com/Menu.JPG', {'type': 'input_image', 'image_url': 'https://example.com/Menu.JPG'}),
        ('https://example.com/menu', {'type': 'input_image', 'image_url': 'https://example.com/menu'}),
    ],
)
async def test_media_url_without_content_type_takes_its_extension_type(url: str, content: dict[str, Any]) -> None:
    """A URL with no content type goes out by its file extension's type, and as an image with no extension."""
    server = ResponsesServer()

    await server.genkit().generate(
        model=MODEL,
        messages=[Message(role=Role.USER, content=[Part(media=Media(url=url))])],
    )

    assert server.bodies[0]['input'][0]['content'] == [content]


@pytest.mark.asyncio
async def test_audio_url_without_content_type_is_rejected() -> None:
    """A URL whose extension names audio fails before the request is sent."""
    server = ResponsesServer()

    result = await server.genkit().generate(
        model=MODEL,
        messages=[Message(role=Role.USER, content=[Part(media=Media(url='https://example.com/clip.mp3'))])],
    )

    assert 'does not take audio/mpeg input' in _failed(result, 'INVALID_ARGUMENT')
    assert server.requests == []


@pytest.mark.asyncio
async def test_a_prompt_only_threaded_tool_loop_chains_on_each_response() -> None:
    """With only the configured id to go on, each turn chains on the previous turn's response."""
    server = ResponsesServer(
        response([function_call('lookup_menu', {'input': 'pho'})], response_id='resp_a', previous_response_id='resp_0'),
        response(
            [function_call('lookup_menu', {'input': 'bun'}, call_id='call_2', item_id='fc_2')],
            response_id='resp_b',
            previous_response_id='resp_a',
        ),
        response([message('Both in stock.')], response_id='resp_c', previous_response_id='resp_b'),
    )
    ai = _with_tools(server)

    result = await ai.generate(
        model=MODEL, prompt='pho and bun?', tools=['lookup_menu'], config={'previousResponseId': 'resp_0'}
    )

    assert result.text == 'Both in stock.'
    assert [b['previous_response_id'] for b in server.bodies] == ['resp_0', 'resp_a', 'resp_b']
    assert server.bodies[1]['input'] == [
        {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'pho: in stock'}
    ]
    assert server.bodies[2]['input'] == [
        {'type': 'function_call_output', 'call_id': 'call_2', 'output': 'bun: in stock'}
    ]
    assert result.message is not None
    assert result.message.metadata == {
        'openai': {'responseId': 'resp_c', 'stored': True, 'previousResponseId': 'resp_b'}
    }


@pytest.mark.asyncio
async def test_a_response_without_a_previous_response_id_records_none() -> None:
    """A response the API did not chain leaves previousResponseId out of the model message metadata."""
    server = ResponsesServer(response([message('Hi.')], previous_response_id=None))

    result = await server.genkit().generate(model=MODEL, prompt='hi', config={'store': True})

    assert result.message is not None
    assert result.message.metadata == {'openai': {'responseId': 'resp_1', 'stored': True}}


@pytest.mark.asyncio
async def test_an_unstored_message_chained_on_the_configured_id_is_not_a_chain_point() -> None:
    """Only a stored response continues the configured id's chain."""
    server = ResponsesServer()

    await server.genkit().generate(
        model=MODEL,
        messages=[
            Message(role=Role.USER, content=[Part.from_text('one')]),
            Message(
                role=Role.MODEL,
                content=[Part.from_text('1')],
                metadata={'openai': {'responseId': 'resp_a', 'stored': False, 'previousResponseId': 'resp_0'}},
            ),
            Message(role=Role.USER, content=[Part.from_text('two')]),
        ],
        config={'previousResponseId': 'resp_0'},
    )

    body = server.bodies[0]
    assert body['previous_response_id'] == 'resp_0'
    assert len(body['input']) == 3


@pytest.mark.asyncio
async def test_media_type_parameters_do_not_hide_the_file_extension() -> None:
    """A content type with parameters still names the file's extension."""
    server = ResponsesServer()
    url = 'data:application/pdf;base64,JVBE'

    await server.genkit().generate(
        model=MODEL,
        messages=[
            Message(
                role=Role.USER,
                content=[Part(media=Media(url=url, content_type='application/pdf; charset=binary'))],
            )
        ],
    )

    assert server.bodies[0]['input'][0]['content'] == [{'type': 'input_file', 'filename': 'file.pdf', 'file_data': url}]


@pytest.mark.asyncio
@pytest.mark.parametrize('content_type', ['audio/mpeg', 'video/mp4', 'Audio/WAV; rate=8000'])
async def test_audio_and_video_input_are_rejected(content_type: str) -> None:
    """The Responses API takes no audio or video input, so the request fails before it is sent."""
    server = ResponsesServer()

    result = await server.genkit().generate(
        model=MODEL,
        messages=[
            Message(
                role=Role.USER,
                content=[Part(media=Media(url='https://example.com/clip', content_type=content_type))],
            )
        ],
    )

    assert content_type.split(';')[0].lower() in _failed(result, 'INVALID_ARGUMENT')
    assert server.requests == []


@pytest.mark.asyncio
async def test_include_asks_for_logprobs_and_unstored_reasoning() -> None:
    """include asks for logprobs with top_logprobs and encrypted reasoning with store false; extra entries are kept."""
    server = ResponsesServer()
    ai = server.genkit()
    extra_include = ['reasoning.encrypted_content', 'message.output_text.logprobs', 'file_search_call.results']

    await ai.generate(model=MODEL, prompt='hi', config={'topLogprobs': 2})
    await ai.generate(model=MODEL, prompt='hi', config={'topLogprobs': 2, 'extra': {'include': extra_include}})
    await ai.generate(model=MODEL, prompt='hi', config={'store': True})
    await ai.generate(model=MODEL, prompt='hi', config={'store': True, 'topLogprobs': 2})
    await ai.generate(model=MODEL, prompt='hi', config={'store': True, 'extra': {'include': extra_include}})

    assert [b.get('include') for b in server.bodies] == [
        ['message.output_text.logprobs', 'reasoning.encrypted_content'],
        ['message.output_text.logprobs', 'reasoning.encrypted_content', 'file_search_call.results'],
        None,
        ['message.output_text.logprobs'],
        extra_include,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('model', 'include'),
    [
        ('gpt-4.1-mini', None),
        ('gpt-4o-mini', None),
        ('my-model-1', None),
        ('gpt-5.4-nano', ['reasoning.encrypted_content']),
        ('gpt-5.4-nano-2026-03-17', ['reasoning.encrypted_content']),
        ('gpt-6-astra', ['reasoning.encrypted_content']),
        ('o3', ['reasoning.encrypted_content']),
        ('o3-pro', ['reasoning.encrypted_content']),
    ],
)
async def test_only_reasoning_models_ask_for_encrypted_reasoning(model: str, include: list[str] | None) -> None:
    """With store false, a model that is not a known reasoning model gets no encrypted reasoning include."""
    server = ResponsesServer()

    await server.genkit().generate(model=OpenAI.responses_model(model), prompt='hi')

    assert server.bodies[0].get('include') == include


@pytest.mark.asyncio
@pytest.mark.parametrize('key', ['version', 'model'])
async def test_encrypted_reasoning_follows_the_model_sent(key: str) -> None:
    """The model sent in the body, not the action's, decides the include."""
    server = ResponsesServer()
    ai = server.genkit()

    await ai.generate(model=OpenAI.responses_model('gpt-4.1-mini'), prompt='hi', config={key: 'gpt-5.4-nano'})
    await ai.generate(model=OpenAI.responses_model('gpt-5.4-nano'), prompt='hi', config={key: 'gpt-4.1-mini'})

    assert [(b['model'], b.get('include')) for b in server.bodies] == [
        ('gpt-5.4-nano', ['reasoning.encrypted_content']),
        ('gpt-4.1-mini', None),
    ]


@pytest.mark.asyncio
async def test_a_non_reasoning_model_keeps_the_callers_include() -> None:
    """A caller include still goes out on a model that gets no encrypted reasoning."""
    server = ResponsesServer()

    await server.genkit().generate(
        model=OpenAI.responses_model('gpt-4.1-mini'),
        prompt='hi',
        config={'extra': {'include': ['message.output_text.logprobs']}},
    )

    assert server.bodies[0]['include'] == ['message.output_text.logprobs']


@pytest.mark.asyncio
async def test_reasoning_without_encrypted_content_is_dropped_on_the_next_turn() -> None:
    """Reasoning without encrypted content, from a model that gets no include, is dropped on the next turn."""
    server = ResponsesServer(response([reasoning('Thinking.', encrypted=None), message('Pho.')]))
    ai = server.genkit()
    model = OpenAI.responses_model('gpt-4.1-mini')

    first = await ai.generate(model=model, prompt='hi')
    follow_up = Message(role=Role.USER, content=[Part.from_text('more')])
    await ai.generate(model=model, messages=[*first.messages, follow_up])

    assert 'include' not in server.bodies[0]
    assert server.bodies[1]['input'] == [
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'hi'}]},
        {
            'type': 'message',
            'status': 'completed',
            'role': 'assistant',
            'content': [{'type': 'output_text', 'logprobs': [], 'text': 'Pho.', 'annotations': []}],
        },
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'more'}]},
    ]
