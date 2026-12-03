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

"""Responses API request bodies built from Genkit requests, and Genkit responses read back."""

import base64
from typing import Any

import pytest
from genkit_openai._models._responses import build_responses_body, from_response, to_responses_input
from genkit_openai._models._utils import status_for_error_code
from genkit_openai._typing import OpenAIConfig

from genkit import FinishReason, GenkitError, Message, Part, Role
from genkit.model import ModelRequest, OutputConfig, ToolDefinition

_PNG = base64.b64encode(b'\x89PNG\r\n\x1a\n' + b'\x00' * 16).decode()


def _user(*parts: Part) -> Message:
    return Message(role=Role.USER, content=list(parts))


def _model(*parts: Part, metadata: dict[str, Any] | None = None) -> Message:
    return Message(role=Role.MODEL, content=list(parts), metadata=metadata)


def _system(text: str) -> Message:
    return Message(role=Role.SYSTEM, content=[Part.from_text(text)])


def _body(request: ModelRequest, action_model: str = 'gpt-5.5-pro', **config: Any) -> dict[str, Any]:
    return build_responses_body(action_model, request, OpenAIConfig(**config))


def _request(*messages: Message, **kwargs: Any) -> ModelRequest:
    return ModelRequest(messages=list(messages) or [_user(Part.from_text('hi'))], **kwargs)


# Input


def test_leading_system_messages_become_instructions_and_later_ones_developer() -> None:
    """Leading system messages join into instructions; a later system message is a developer message."""
    instructions, items = to_responses_input(
        [_system('Be brief.'), _system('Use metric.'), _user(Part.from_text('hi')), _system('Now be formal.')],
        store=False,
    )

    assert instructions == 'Be brief.\n\nUse metric.'
    assert items == [
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'hi'}]},
        {'role': 'developer', 'content': 'Now be formal.'},
    ]


def test_non_text_system_part_raises() -> None:
    """A system message carrying media raises INVALID_ARGUMENT."""
    system = Message(role=Role.SYSTEM, content=[Part.from_media('https://x.example/a.png', 'image/png')])

    with pytest.raises(GenkitError) as raised:
        to_responses_input([system, _user(Part.from_text('hi'))], store=False)

    assert raised.value.status == 'INVALID_ARGUMENT'


@pytest.mark.parametrize(
    ('part', 'expected'),
    [
        (
            Part.from_media('https://x.example/a.png', 'image/png'),
            {'type': 'input_image', 'image_url': 'https://x.example/a.png', 'detail': 'auto'},
        ),
        (
            Part.from_media('https://x.example/a'),
            {'type': 'input_image', 'image_url': 'https://x.example/a', 'detail': 'auto'},
        ),
        (
            Part.from_media('data:application/pdf;base64,JVBE'),
            {'type': 'input_file', 'filename': 'input.pdf', 'file_data': 'data:application/pdf;base64,JVBE'},
        ),
        (
            Part.from_media('https://x.example/menu.pdf', 'application/pdf'),
            {'type': 'input_file', 'file_url': 'https://x.example/menu.pdf'},
        ),
        (
            Part.from_media('data:application/pdf;base64,JVBE', 'application/pdf; charset=binary'),
            {'type': 'input_file', 'filename': 'input.pdf', 'file_data': 'data:application/pdf;base64,JVBE'},
        ),
        (Part.from_data({'dish': 'soup'}), {'type': 'input_text', 'text': '{"dish": "soup"}'}),
        (Part.model_validate({'data': None}), {'type': 'input_text', 'text': 'null'}),
    ],
    ids=['image', 'no-content-type', 'pdf-data-url', 'pdf-url', 'mime-params', 'data', 'null-data'],
)
def test_user_parts_map_to_input_content(part: Part, expected: dict[str, Any]) -> None:
    """User media, files and data parts become input_image, input_file or input_text."""
    _, items = to_responses_input([_user(part)], store=False)

    assert items == [{'role': 'user', 'content': [expected]}]


@pytest.mark.parametrize('content_type', ['audio/mpeg', 'video/mp4'])
def test_audio_and_video_input_raise(content_type: str) -> None:
    """Audio and video parts raise INVALID_ARGUMENT naming the type."""
    with pytest.raises(GenkitError) as raised:
        to_responses_input([_user(Part.from_media('https://x.example/a', content_type))], store=False)

    assert raised.value.status == 'INVALID_ARGUMENT'
    assert content_type in str(raised.value)


def test_model_text_with_item_id_replays_as_message_item_one_entry_per_part() -> None:
    """Consecutive text parts with one itemId replay as one message item with an output_text entry each."""
    citation = {'type': 'url_citation', 'url': 'https://x.example', 'start_index': 0, 'end_index': 3, 'title': 'X'}
    turn = _model(
        Part.from_text('One. ', metadata={'itemId': 'msg_1', 'annotations': [citation]}),
        Part.from_text('Two.', metadata={'itemId': 'msg_1'}),
        Part.from_text('Plain.'),
    )

    _, items = to_responses_input([_user(Part.from_text('hi')), turn], store=True)

    assert items[1:] == [
        {
            'type': 'message',
            'id': 'msg_1',
            'role': 'assistant',
            'status': 'completed',
            'content': [
                {'type': 'output_text', 'text': 'One. ', 'annotations': [citation]},
                {'type': 'output_text', 'text': 'Two.', 'annotations': []},
            ],
        },
        {'role': 'assistant', 'content': 'Plain.'},
    ]


def test_reasoning_parts_fold_by_item_id_and_reasoning_without_id_is_dropped() -> None:
    """Reasoning parts sharing an itemId fold into one item; empty summaries are skipped."""
    turn = _model(
        Part.from_reasoning('First.', metadata={'itemId': 'rs_1', 'encryptedContent': 'enc'}),
        Part.from_reasoning('', metadata={'itemId': 'rs_1'}),
        Part.from_reasoning('Second.', metadata={'itemId': 'rs_1'}),
        Part.from_reasoning('Elsewhere.'),
        Part.from_reasoning('', metadata={'itemId': 'rs_2', 'encryptedContent': 'enc2'}),
        Part.from_text('Done.', metadata={'itemId': 'msg_1'}),
    )

    _, items = to_responses_input([turn], store=False)

    assert items[:2] == [
        {
            'type': 'reasoning',
            'id': 'rs_1',
            'summary': [{'type': 'summary_text', 'text': 'First.'}, {'type': 'summary_text', 'text': 'Second.'}],
            'encrypted_content': 'enc',
        },
        {'type': 'reasoning', 'id': 'rs_2', 'summary': [], 'encrypted_content': 'enc2'},
    ]
    assert items[2]['id'] == 'msg_1'


def test_stateless_turn_without_encrypted_reasoning_drops_it_and_strips_ids() -> None:
    """With store off, a turn whose reasoning has no encrypted content loses it and its item ids."""
    turn = _model(
        Part.from_reasoning('Thinking.', metadata={'itemId': 'rs_1'}),
        Part.from_text('Answer.', metadata={'itemId': 'msg_1'}),
        Part.from_tool_request('lookup', {'q': 'x'}, ref='call_1', metadata={'itemId': 'fc_1'}),
    )
    later = _model(Part.from_text('Later.', metadata={'itemId': 'msg_2'}))

    _, items = to_responses_input([turn, _user(Part.from_text('ok')), later], store=False)

    assert items[0] == {'role': 'assistant', 'content': 'Answer.'}
    assert items[1] == {'type': 'function_call', 'call_id': 'call_1', 'name': 'lookup', 'arguments': '{"q": "x"}'}
    assert items[3]['id'] == 'msg_2'


def test_stored_turn_keeps_reasoning_ids_without_encrypted_content() -> None:
    """With store on, reasoning without encrypted content replays by id."""
    turn = _model(Part.from_reasoning('', metadata={'itemId': 'rs_1'}), Part.from_text('A', metadata={'itemId': 'm'}))

    _, items = to_responses_input([turn], store=True)

    assert items[0] == {'type': 'reasoning', 'id': 'rs_1', 'summary': []}
    assert items[1]['id'] == 'm'


def test_explicit_null_data_does_not_hide_the_part_kind() -> None:
    """A tool request or response that also carries `data: null` replays as its own kind, not as data."""
    request = Part.model_validate({'toolRequest': {'name': 'w', 'ref': 'call_1', 'input': {}}, 'data': None})
    response = Part.model_validate({'toolResponse': {'name': 'w', 'ref': 'call_1', 'output': 'ok'}, 'data': None})

    _, items = to_responses_input([_model(request), _user(response)], store=False)

    assert items == [
        {'type': 'function_call', 'call_id': 'call_1', 'name': 'w', 'arguments': '{}'},
        {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'ok'},
    ]


def test_tool_response_becomes_function_call_output() -> None:
    """String tool output is sent as is; anything else as JSON."""
    tool = Message(
        role=Role.TOOL,
        content=[
            Part.from_tool_response('a', 'plain', ref='call_1'),
            Part.from_tool_response('b', {'ok': True}, ref='call_2'),
        ],
    )

    _, items = to_responses_input([tool], store=False)

    assert items == [
        {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'plain'},
        {'type': 'function_call_output', 'call_id': 'call_2', 'output': '{"ok": true}'},
    ]


def test_custom_responses_item_is_replayed_verbatim() -> None:
    """A hosted tool item kept in Part.custom goes back exactly as it came."""
    search = {'type': 'web_search_call', 'id': 'ws_1', 'status': 'completed', 'action': {'type': 'search'}}
    turn = _model(Part.from_custom({'responsesItem': search}), Part.from_text('Found it.', metadata={'itemId': 'm'}))

    _, items = to_responses_input([turn], store=False)

    assert items[0] == search


def test_generated_image_is_replayed_with_its_result_when_stored() -> None:
    """With store on, a generated image part rebuilds its input item from id, status and result."""
    item = {'type': 'image_generation_call', 'id': 'ig_1', 'status': 'completed', 'size': '1024x1024'}
    part = Part.from_media(f'data:image/png;base64,{_PNG}', 'image/png').model_copy(
        update={'custom': {'responsesItem': item}}
    )

    _, items = to_responses_input([_model(part)], store=True)

    assert items == [{'type': 'image_generation_call', 'id': 'ig_1', 'status': 'completed', 'result': _PNG}]


def test_generated_image_is_dropped_without_store() -> None:
    """Without store, a generated image is left out of the replayed turn; its text stays."""
    item = {'type': 'image_generation_call', 'id': 'ig_1', 'status': 'completed'}
    image = Part.from_media(f'data:image/png;base64,{_PNG}', 'image/png').model_copy(
        update={'custom': {'responsesItem': item}}
    )
    pending = Part.from_custom({'responsesItem': {'type': 'image_generation_call', 'id': 'ig_2'}})

    _, items = to_responses_input([_model(image, pending, Part.from_text('done'))], store=False)

    assert items == [{'role': 'assistant', 'content': 'done'}]


def test_other_media_in_model_turn_raises() -> None:
    """Media in a model turn that the model did not generate raises INVALID_ARGUMENT."""
    with pytest.raises(GenkitError) as raised:
        to_responses_input([_model(Part.from_media('https://x.example/a.png', 'image/png'))], store=False)

    assert raised.value.status == 'INVALID_ARGUMENT'


def test_previous_response_id_trims_after_system_hoisting() -> None:
    """System messages are hoisted from the whole history before trimming at the matching turn."""
    messages = [
        _system('Be brief.'),
        _user(Part.from_text('hi')),
        _model(Part.from_text('Hello.'), metadata={'responseId': 'resp_1'}),
        _user(Part.from_text('again')),
    ]

    instructions, items = to_responses_input(messages, store=True, previous_response_id='resp_1')

    assert instructions == 'Be brief.'
    assert items == [{'role': 'user', 'content': [{'type': 'input_text', 'text': 'again'}]}]


def test_previous_response_id_not_in_history_sends_everything() -> None:
    """A previous_response_id no model turn carries leaves the history whole."""
    messages = [_user(Part.from_text('hi')), _model(Part.from_text('Hello.')), _user(Part.from_text('again'))]

    _, items = to_responses_input(messages, store=True, previous_response_id='resp_other')

    assert len(items) == 3


# Body


def test_body_maps_reused_config_fields() -> None:
    """Reasoning effort, summary, verbosity and the reply cap go to their Responses API places."""
    body = _body(
        _request(),
        reasoning_effort='high',
        reasoning_summary='auto',
        verbosity='low',
        max_output_tokens=100,
        temperature=0.5,
        top_k=3,
        service_tier='flex',
        metadata={'k': 'v'},
        safety_identifier='u1',
        prompt_cache_key='pk',
        parallel_tool_calls=False,
    )

    assert body['reasoning'] == {'effort': 'high', 'summary': 'auto'}
    assert body['text'] == {'verbosity': 'low'}
    assert body['max_output_tokens'] == 100
    assert body['temperature'] == 0.5
    assert body['service_tier'] == 'flex'
    assert body['metadata'] == {'k': 'v'}
    assert body['safety_identifier'] == 'u1'
    assert body['prompt_cache_key'] == 'pk'
    assert body['parallel_tool_calls'] is False
    assert 'top_k' not in body
    assert body['store'] is False


def test_body_sends_no_null_or_empty_nested_fields() -> None:
    """A bare request sends no reasoning, text, tools, instructions or null values."""
    body = _body(_request(), action_model='gpt-4.1')

    assert body == {
        'model': 'gpt-4.1',
        'input': [{'role': 'user', 'content': [{'type': 'input_text', 'text': 'hi'}]}],
        'store': False,
    }


@pytest.mark.parametrize(
    ('model', 'store', 'include'),
    [
        ('gpt-5.5-pro', None, ['reasoning.encrypted_content']),
        ('o3-pro', False, ['reasoning.encrypted_content']),
        ('gpt-5.3-codex', None, ['reasoning.encrypted_content']),
        ('gpt-5.5-pro', True, None),
        ('gpt-4.1', None, None),
        ('gpt-5-chat-latest', None, None),
        ('gpt-5-search-api', None, None),
    ],
)
def test_encrypted_reasoning_include_follows_store_and_family(
    model: str, store: bool | None, include: list[str] | None
) -> None:
    """Encrypted reasoning is asked for only with store off and a reasoning model."""
    body = _body(_request(), action_model=model, store=store)

    assert body.get('include') == include


def test_extra_include_reasoning_and_text_merge() -> None:
    """extra include unions with Genkit's; extra reasoning and text merge key by key."""
    body = _body(
        _request(),
        reasoning_effort='low',
        top_logprobs=2,
        extra={
            'include': ['file_search_call.results', 'reasoning.encrypted_content'],
            'reasoning': {'summary': 'detailed'},
            'text': {'verbosity': 'high'},
            'prompt': {'id': 'pmpt_1'},
        },
    )

    assert body['include'] == [
        'reasoning.encrypted_content',
        'message.output_text.logprobs',
        'file_search_call.results',
    ]
    assert body['top_logprobs'] == 2
    assert body['reasoning'] == {'effort': 'low', 'summary': 'detailed'}
    assert body['text'] == {'verbosity': 'high'}
    assert body['prompt'] == {'id': 'pmpt_1'}


@pytest.mark.parametrize('field', ['background', 'conversation', 'input', 'store', 'previous_response_id', 'tools'])
def test_extra_managed_fields_raise(field: str) -> None:
    """extra can't set fields Genkit builds or manages."""
    with pytest.raises(GenkitError) as raised:
        _body(_request(), extra={field: True})

    assert raised.value.status == 'INVALID_ARGUMENT'
    assert field in str(raised.value)


@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('stop_sequences', ['x']),
        ('n', 2),
        ('frequency_penalty', 0.1),
        ('presence_penalty', 0.1),
        ('logit_bias', {'1': 1}),
        ('logprobs', True),
        ('seed', 1),
        ('response_format', {'type': 'text'}),
        ('modalities', ['text']),
        ('audio', {}),
        ('prediction', {}),
        ('stream_options', {}),
        ('web_search_options', {}),
        ('stream', True),
    ],
)
def test_chat_only_fields_raise(field: str, value: object) -> None:
    """Chat Completions settings raise INVALID_ARGUMENT naming the field."""
    with pytest.raises(GenkitError) as raised:
        build_responses_body('gpt-5.5-pro', _request(), OpenAIConfig.model_validate({field: value}))

    assert raised.value.status == 'INVALID_ARGUMENT'
    assert field in str(raised.value)


def test_reasoning_effort_max_raises() -> None:
    """reasoning_effort='max' is Mistral's and raises."""
    with pytest.raises(GenkitError):
        _body(_request(), reasoning_effort='max')


def test_version_pins_the_wire_model() -> None:
    """version replaces the action's model id; config.model wins over both."""
    assert _body(_request(), version='gpt-5.5-pro-2026-04-23')['model'] == 'gpt-5.5-pro-2026-04-23'
    assert _body(_request(), version='v', model='gpt-5.4-pro')['model'] == 'gpt-5.4-pro'


@pytest.mark.parametrize(
    ('output', 'expected'),
    [
        (
            {'format': 'json', 'schema': {'title': 'Dish', 'type': 'object', 'properties': {'n': {}}}},
            {
                'type': 'json_schema',
                'name': 'Dish',
                'schema': {
                    'title': 'Dish',
                    'type': 'object',
                    'properties': {'n': {}},
                    'required': ['n'],
                    'additionalProperties': False,
                },
                'strict': True,
            },
        ),
        ({'format': 'json'}, {'type': 'json_object'}),
        ({'format': 'text'}, {'type': 'text'}),
    ],
    ids=['schema', 'json', 'text'],
)
def test_output_format_goes_to_text_format(output: dict[str, Any], expected: dict[str, Any]) -> None:
    """JSON output with a schema is a flat strict json_schema format; without one, json_object."""
    assert _body(_request(output=OutputConfig(**output)))['text'] == {'format': expected}


def test_tools_wrap_scalar_inputs_and_append_config_tools() -> None:
    """Function tools are strict; a scalar input rides under `input`; config tools follow; tool_choice rides along."""
    request = _request(
        tools=[
            ToolDefinition(name='city', description='A city', input_schema={'type': 'string'}),
            ToolDefinition(
                name='order',
                description='',
                input_schema={'type': 'object', 'properties': {'dish': {'type': 'string'}}},
            ),
        ],
        tool_choice='required',
    )

    body = _body(request, tools=[{'type': 'web_search'}])

    assert body['tools'] == [
        {
            'type': 'function',
            'name': 'city',
            'description': 'A city',
            'parameters': {
                'type': 'object',
                'properties': {'input': {'type': 'string'}},
                'required': ['input'],
                'additionalProperties': False,
            },
            'strict': True,
        },
        {
            'type': 'function',
            'name': 'order',
            'description': '',
            'parameters': {
                'type': 'object',
                'properties': {'dish': {'type': 'string'}},
                'required': ['dish'],
                'additionalProperties': False,
            },
            'strict': True,
        },
        {'type': 'web_search'},
    ]
    assert body['tool_choice'] == 'required'


def test_wrapped_tool_request_replays_wrapped() -> None:
    """An earlier call to a scalar-input tool replays as `{"input": ...}`."""
    request = _request(
        _user(Part.from_text('weather?')),
        _model(Part.from_tool_request('city', 'Paris', ref='call_1')),
        tools=[ToolDefinition(name='city', description='', input_schema={'type': 'string'})],
    )

    body = _body(request)

    assert body['input'][1]['arguments'] == '{"input": "Paris"}'


# Response


def _resp(output: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {'id': 'resp_1', 'model': 'gpt-5.5-pro', 'status': 'completed', 'output': output, **extra}


def test_from_response_reads_reasoning_text_and_function_call() -> None:
    """Reasoning, text and a function call come back as parts carrying their item ids."""
    response = from_response(
        _resp(
            [
                {
                    'type': 'reasoning',
                    'id': 'rs_1',
                    'summary': [{'type': 'summary_text', 'text': 'A'}, {'type': 'summary_text', 'text': 'B'}],
                    'encrypted_content': 'enc',
                },
                {
                    'type': 'message',
                    'id': 'msg_1',
                    'role': 'assistant',
                    'status': 'completed',
                    'content': [{'type': 'output_text', 'text': 'Hi', 'annotations': [{'type': 'url_citation'}]}],
                },
                {'type': 'function_call', 'id': 'fc_1', 'call_id': 'call_1', 'name': 'f', 'arguments': '{"a": 1}'},
            ],
            usage={
                'input_tokens': 10,
                'output_tokens': 4,
                'total_tokens': 14,
                'input_tokens_details': {'cached_tokens': 2},
                'output_tokens_details': {'reasoning_tokens': 3},
            },
        ),
        _request(),
    )

    assert response.message is not None
    parts = response.message.content
    assert parts[0].reasoning == 'A'
    assert parts[0].metadata == {'itemId': 'rs_1', 'encryptedContent': 'enc'}
    assert parts[1].reasoning == 'B'
    assert parts[1].metadata == {'itemId': 'rs_1'}
    assert parts[2].text == 'Hi'
    assert parts[2].metadata == {'itemId': 'msg_1', 'annotations': [{'type': 'url_citation'}]}
    assert parts[3].tool_request is not None
    assert parts[3].tool_request.ref == 'call_1'
    assert parts[3].tool_request.input == {'a': 1}
    assert parts[3].metadata == {'itemId': 'fc_1'}
    assert response.message.metadata == {'responseId': 'resp_1'}
    assert response.finish_reason == FinishReason.STOP
    assert response.usage is not None
    assert response.usage.input_tokens == 10
    assert response.usage.thoughts_tokens == 3
    assert response.usage.cached_content_tokens == 2
    assert response.custom == {'id': 'resp_1', 'model': 'gpt-5.5-pro', 'status': 'completed'}
    assert response.raw is not None


def test_encrypted_only_reasoning_is_an_empty_reasoning_part() -> None:
    """A reasoning item with no summary keeps its id and encrypted content on an empty part."""
    response = from_response(
        _resp([{'type': 'reasoning', 'id': 'rs_1', 'summary': [], 'encrypted_content': 'enc'}]), _request()
    )

    assert response.message is not None
    [part] = response.message.content
    assert part.reasoning == ''
    assert part.metadata == {'itemId': 'rs_1', 'encryptedContent': 'enc'}


def test_refusal_is_blocked_with_the_refusal_as_finish_message() -> None:
    """A refusal comes back as one custom part with finish_reason BLOCKED and the refusal text."""
    item = {
        'type': 'message',
        'id': 'msg_1',
        'role': 'assistant',
        'status': 'completed',
        'content': [{'type': 'refusal', 'refusal': "I can't help with that."}],
    }

    response = from_response(_resp([item]), _request())

    assert response.finish_reason == FinishReason.BLOCKED
    assert response.finish_message == "I can't help with that."
    assert response.message is not None
    assert response.message.content[0].custom == {'responsesItem': item}


def test_hosted_tool_items_are_kept_as_custom_parts() -> None:
    """Items with no Genkit part kind are kept whole in Part.custom."""
    search = {'type': 'web_search_call', 'id': 'ws_1', 'status': 'completed'}

    response = from_response(_resp([search]), _request())

    assert response.message is not None
    assert response.message.content[0].custom == {'responsesItem': search}


def test_image_generation_call_is_a_media_part() -> None:
    """A generated image is a media part with its MIME type sniffed; the item rides along without the result."""
    item = {'type': 'image_generation_call', 'id': 'ig_1', 'status': 'completed', 'result': _PNG}

    response = from_response(_resp([item]), _request())

    assert response.message is not None
    [part] = response.message.content
    assert part.media is not None
    assert part.media.content_type == 'image/png'
    assert part.media.url == f'data:image/png;base64,{_PNG}'
    assert part.custom == {'responsesItem': {'type': 'image_generation_call', 'id': 'ig_1', 'status': 'completed'}}


@pytest.mark.parametrize(
    ('reason', 'finish'),
    [
        ('max_output_tokens', FinishReason.LENGTH),
        ('content_filter', FinishReason.BLOCKED),
        ('other', FinishReason.OTHER),
    ],
)
def test_incomplete_status_maps_to_finish_reason(reason: str, finish: FinishReason) -> None:
    """An incomplete response reports why it stopped."""
    response = from_response(
        _resp([], status='incomplete', incomplete_details={'reason': reason}),
        _request(),
    )

    assert response.finish_reason == finish


def test_truncated_function_call_arguments_are_kept_raw_on_length() -> None:
    """A function call cut off by the token cap keeps its raw argument text."""
    response = from_response(
        _resp(
            [{'type': 'function_call', 'id': 'fc', 'call_id': 'c', 'name': 'f', 'arguments': '{"a": '}],
            status='incomplete',
            incomplete_details={'reason': 'max_output_tokens'},
        ),
        _request(),
    )

    assert response.message is not None
    assert response.message.content[0].tool_request is not None
    assert response.message.content[0].tool_request.input == '{"a": '


def test_failed_status_raises_with_mapped_status() -> None:
    """A failed response raises a GenkitError whose status follows the error code."""
    with pytest.raises(GenkitError) as raised:
        from_response(
            _resp([], status='failed', error={'code': 'rate_limit_exceeded', 'message': 'Slow down'}), _request()
        )

    assert raised.value.status == 'RESOURCE_EXHAUSTED'
    assert 'Slow down' in str(raised.value)


def test_empty_completed_response_is_internal() -> None:
    """A completed response with no output raises INTERNAL."""
    with pytest.raises(GenkitError) as raised:
        from_response(_resp([]), _request())

    assert raised.value.status == 'INTERNAL'


def test_wrapped_tool_request_comes_back_unwrapped() -> None:
    """A call to a scalar-input tool hands the tool its bare value."""
    request = _request(tools=[ToolDefinition(name='city', description='', input_schema={'type': 'string'})])

    response = from_response(
        _resp([
            {'type': 'function_call', 'id': 'fc', 'call_id': 'c', 'name': 'city', 'arguments': '{"input": "Rome"}'}
        ]),
        request,
    )

    assert response.message is not None
    assert response.message.content[0].tool_request is not None
    assert response.message.content[0].tool_request.input == 'Rome'
    assert response.message.content[0].metadata == {'itemId': 'fc'}


@pytest.mark.parametrize(
    ('code', 'status'),
    [
        ('invalid_prompt', 'INVALID_ARGUMENT'),
        ('invalid_image_format', 'INVALID_ARGUMENT'),
        ('image_too_large', 'INVALID_ARGUMENT'),
        ('vector_store_timeout', 'DEADLINE_EXCEEDED'),
        ('rate_limit_exceeded', 'RESOURCE_EXHAUSTED'),
        ('server_error', 'INTERNAL'),
        ('brand_new', 'UNKNOWN'),
        (None, 'UNKNOWN'),
    ],
)
def test_status_for_error_code(code: str | None, status: str) -> None:
    """Responses API error codes map to Genkit statuses; unknown ones are UNKNOWN."""
    assert status_for_error_code(code) == status


def test_system_message_text_parts_join_with_blank_line() -> None:
    """A system message's text parts join with a blank line in instructions."""
    system = Message(role=Role.SYSTEM, content=[Part.from_text('Be brief.'), Part.from_text('Use metric.')])

    instructions, _ = to_responses_input([system, _user(Part.from_text('hi'))], store=False)

    assert instructions == 'Be brief.\n\nUse metric.'
