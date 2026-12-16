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

import copy
from typing import Any

import httpx
import pytest
from genkit_openai import OpenAI
from genkit_openai._models._responses_items import input_from_messages, parts_from_output
from responses_fakes import ResponsesServer, function_call, message, reasoning, response
from structlog.testing import capture_logs

from genkit import FinishReason, Genkit, Media, Message, ModelResponse, Part, Role
from genkit.model import ToolRequest, ToolResponse

MODEL = OpenAI.responses_model('gpt-5-nano')

_CITATION = {'type': 'url_citation', 'start_index': 0, 'end_index': 4, 'url': 'https://example.com', 'title': 'Menu'}


def _output() -> list[dict[str, Any]]:
    cited = message('Pho', 'is in stock.', item_id='msg_2', phase='final_answer')
    cited['content'][0]['annotations'] = [_CITATION]
    return [
        reasoning('Thinking about pho.', 'Checking stock.', item_id='rs_1'),
        reasoning(item_id='rs_2'),
        function_call('lookup_menu', {'dish': 'pho'}, call_id='call_9', item_id='fc_9'),
        {'id': 'ws_1', 'type': 'web_search_call', 'status': 'completed', 'action': {'type': 'search', 'query': 'pho'}},
        {'id': 'ci_1', 'type': 'code_interpreter_call', 'status': 'completed', 'code': 'print(1)', 'container_id': 'c'},
        {'id': 'mcp_1', 'type': 'mcp_call', 'name': 'menu', 'arguments': '{}', 'server_label': 's', 'output': 'x'},
        {'id': 'new_1', 'type': 'future_item', 'payload': {'a': 1}},
        {
            'id': 'ig_1',
            'type': 'image_generation_call',
            'status': 'completed',
            'output_format': 'webp',
            'result': 'UklG',
        },
        cited,
    ]


def _model_message(output: list[dict[str, Any]], *, stored: bool | None = True) -> Message:
    parts, _ = parts_from_output(copy.deepcopy(output), response_completed=True)
    metadata = {'openai': {'stored': stored}} if stored is not None else None
    return Message(role=Role.MODEL, content=parts, metadata=metadata)


def _replay(*messages: Message, stateless: bool = True) -> list[dict[str, Any]]:
    _, items = input_from_messages(list(messages), stateless=stateless)
    return items


def test_round_trip_replays_the_output_exactly() -> None:
    """Parts made from an output replay as the same items, ids, phase and unknown fields included."""
    output = _output()

    assert _replay(_model_message(output)) == output


def test_parts_and_envelopes() -> None:
    """Each part keeps its item without its own content; annotations live only on the part."""
    parts = _model_message(_output()).content

    first, second = parts[0], parts[1]
    assert first.reasoning == 'Thinking about pho.'
    assert first.metadata == {
        'openai': {
            'item': {
                'id': 'rs_1',
                'type': 'reasoning',
                'encrypted_content': 'enc-test',
                'summary': [{'type': 'summary_text'}],
            }
        }
    }
    assert second.reasoning == 'Checking stock.'
    assert parts[2].custom == {'openai': {'type': 'reasoning'}}
    assert parts[3].tool_request == ToolRequest(ref='call_9', name='lookup_menu', input={'dish': 'pho'})
    assert parts[3].metadata == {
        'openai': {'item': {'id': 'fc_9', 'type': 'function_call', 'status': 'completed', 'call_id': 'call_9'}}
    }
    assert [p.custom for p in parts[4:8]] == [
        {'openai': {'type': 'web_search_call'}},
        {'openai': {'type': 'code_interpreter_call'}},
        {'openai': {'type': 'mcp_call'}},
        {'openai': {'type': 'future_item'}},
    ]
    image = parts[8]
    assert image.media is not None
    assert image.media.url == 'data:image/webp;base64,UklG'
    assert 'result' not in image.metadata['openai']['item']  # type: ignore[index]
    cited, rest = parts[9], parts[10]
    assert cited.text == 'Pho'
    assert cited.metadata == {
        'openai': {
            'item': {
                'id': 'msg_2',
                'type': 'message',
                'status': 'completed',
                'role': 'assistant',
                'phase': 'final_answer',
                'content': [{'type': 'output_text', 'logprobs': []}],
            },
            'annotations': [_CITATION],
        }
    }
    assert rest.text == 'is in stock.'
    assert 'annotations' not in rest.metadata['openai']  # type: ignore[index]


def test_edited_parts_send_their_edits() -> None:
    """Edited text, summary, tool name and input are what is replayed."""
    output = [reasoning('old summary'), function_call('lookup_menu', {'dish': 'pho'}), message('old text')]
    msg = _model_message(output)
    msg.content[0] = msg.content[0].model_copy(update={'reasoning': 'new summary'})
    request = ToolRequest(ref='call_1', name='check_allergens', input={'dish': 'laksa'})
    msg.content[1] = msg.content[1].model_copy(update={'tool_request': request})
    msg.content[2] = msg.content[2].model_copy(update={'text': 'new text'})

    items = _replay(msg)

    assert items[0]['summary'] == [{'type': 'summary_text', 'text': 'new summary'}]
    assert items[0]['encrypted_content'] == 'enc-test'
    assert (items[1]['name'], items[1]['arguments']) == ('check_allergens', '{"dish": "laksa"}')
    assert items[2]['content'][0]['text'] == 'new text'
    assert items[2]['id'] == 'msg_1'


def test_removed_parts_remove_their_content() -> None:
    """Removing the middle text part of a message drops exactly its entry; removing reasoning drops the item."""
    msg = _model_message([reasoning('r'), message('a', 'b', 'c')])
    msg.content = [p for p in msg.content if p.text != 'b' and p.reasoning is None]

    items = _replay(msg)

    assert len(items) == 1
    assert [entry['text'] for entry in items[0]['content']] == ['a', 'c']


def test_parts_without_envelopes_are_rebuilt_without_ids() -> None:
    """A chat-made or hand-made model turn replays from Genkit fields; foreign reasoning and custom are dropped."""
    msg = Message(
        role=Role.MODEL,
        content=[
            Part.from_reasoning('foreign thinking'),
            Part.from_text('Hello'),
            Part(data={'a': 1}),
            Part(custom={'other': True}),
            Part(tool_request=ToolRequest(ref='call_1', name='lookup_menu', input={'dish': 'pho'})),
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
        {'type': 'function_call', 'call_id': 'call_1', 'name': 'lookup_menu', 'arguments': '{"dish": "pho"}'},
    ]


def test_an_item_id_is_never_sent_twice() -> None:
    """A message run broken by a plain part replays its second run without the repeated id."""
    msg = _model_message([message('a', 'c')])
    msg.content.insert(1, Part.from_text('b'))

    items = _replay(msg, _model_message([message('d')]))

    assert [i.get('id') for i in items] == ['msg_1', None, None, None]
    assert [[e['text'] for e in i['content']] for i in items] == [['a'], ['b'], ['c'], ['d']]


def test_media_in_a_model_turn_without_a_generated_image_is_dropped() -> None:
    """Assistant input takes only text, so model media with no image envelope is dropped with a warning."""
    plain = Message(
        role=Role.MODEL, content=[Part(media=Media(url='https://example.com/a.png')), Part.from_text('Here it is.')]
    )

    with capture_logs() as logs:
        items = _replay(plain)

    assert [i['type'] for i in items] == ['message']
    assert [entry['log_level'] for entry in logs if 'media' in entry['event']] == ['warning']


_PNG = 'data:image/png;base64,iVBORw0KGgo='
_PDF = 'data:application/pdf;base64,JVBERi0='


def _tool_message(*responses: ToolResponse) -> Message:
    return Message(role=Role.TOOL, content=[Part(tool_response=r) for r in responses])


def test_tool_content_joins_the_output_and_its_media_follows_all_outputs() -> None:
    """Text content joins a tool's output; media goes in one user item after the outputs, headed by each tool."""
    photo = ToolResponse(
        name='photo',
        ref='call_1',
        output={'dish': 'pho'},
        content=[
            {'text': 'Fresh today.'},
            {'media': {'url': _PNG, 'contentType': 'image/png'}},
            {'media': {'url': 'https://example.com/menu.pdf', 'contentType': 'application/pdf'}},
            {'media': {'url': 'https://example.com/order.mp3'}},
            {'media': {'url': 'data:text/plain;base64,c2F1Y2U6IG7GsOG7m2MgbeG6r20='}},
            {'resource': {'uri': 'menu://pho'}},
        ],
    )
    receipt = ToolResponse(name='receipt', ref='call_2', content=[{'media': {'url': _PDF}}])

    assert _replay(_tool_message(photo, receipt)) == [
        {
            'type': 'function_call_output',
            'call_id': 'call_1',
            'output': '\n\n'.join([
                '{"dish": "pho"}',
                'Fresh today.',
                '[application/pdf content omitted: not supported by the model]',
                '[audio/mpeg content omitted: not supported by the model]',
                'sauce: nước mắm',
                'Resource: menu://pho',
                '[1 media part(s) follow in the next message]',
            ]),
        },
        {'type': 'function_call_output', 'call_id': 'call_2', 'output': '[1 media part(s) follow in the next message]'},
        {
            'role': 'user',
            'content': [
                {'type': 'input_text', 'text': 'Media returned by tool "photo":'},
                {'type': 'input_image', 'image_url': _PNG},
                {'type': 'input_text', 'text': 'Media returned by tool "receipt":'},
                {'type': 'input_file', 'filename': 'file.pdf', 'file_data': _PDF},
            ],
        },
    ]


def test_tool_media_in_a_model_message_follows_its_items() -> None:
    """Media from a tool response in a model message goes in a user item after that message's items."""
    msg = Message(
        role=Role.MODEL,
        content=[
            Part(tool_response=ToolResponse(name='photo', ref='call_1', content=[{'media': {'url': _PNG}}])),
            Part.from_text('Here it is.'),
        ],
    )

    assert _replay(msg) == [
        {'type': 'function_call_output', 'call_id': 'call_1', 'output': '[1 media part(s) follow in the next message]'},
        {
            'type': 'message',
            'role': 'assistant',
            'content': [{'type': 'output_text', 'text': 'Here it is.', 'annotations': []}],
        },
        {
            'role': 'user',
            'content': [
                {'type': 'input_text', 'text': 'Media returned by tool "photo":'},
                {'type': 'input_image', 'image_url': _PNG},
            ],
        },
    ]


def test_tool_output_without_content_is_unchanged() -> None:
    """A tool with only an output sends just that output, and no user item follows."""
    assert _replay(_tool_message(ToolResponse(name='count', ref='call_1', output=3))) == [
        {'type': 'function_call_output', 'call_id': 'call_1', 'output': '3'}
    ]


@pytest.mark.parametrize('url', ['https://example.com/a.png', 'data:image/png,AAAA', 'data:image/png;base64,'])
@pytest.mark.parametrize('stateless', [True, False])
def test_a_stored_image_without_base64_data_is_sent_by_id(url: str, stateless: bool) -> None:
    """A stored image whose media is not a base64 data URL is sent by its id with no result."""
    generated = _model_message([_IMAGE])
    generated.content[0] = Part(media=Media(url=url), metadata=generated.content[0].metadata)

    items = _replay(generated, stateless=stateless)

    assert items == [{'id': 'ig_1', 'type': 'image_generation_call', 'status': 'completed', 'result': None}]


def test_message_metadata_that_is_not_a_mapping_is_ignored() -> None:
    """A model message whose openai metadata is not a dict replays as unstored."""
    msg = Message(role=Role.MODEL, content=[Part.from_text('hi')], metadata={'openai': 'oops'})

    assert [i['type'] for i in _replay(msg)] == ['message']


def test_mixed_regime_drops_reasoning_without_encrypted_content() -> None:
    """Replayed with store false, a stored reasoning item is dropped and that turn's ids are stripped."""
    stored = _model_message([reasoning('r', encrypted=None), function_call('lookup_menu', {})])
    current = _model_message([reasoning('r', item_id='rs_2'), message('ok', item_id='msg_2')])

    items = _replay(stored, current)

    assert items[0] == {
        'type': 'function_call',
        'status': 'completed',
        'call_id': 'call_1',
        'name': 'lookup_menu',
        'arguments': '{}',
    }
    assert items[1]['id'] == 'rs_2'
    assert items[2]['id'] == 'msg_2'
    assert _replay(stored, stateless=False)[0]['id'] == 'rs_1'


_IMAGE = {'id': 'ig_1', 'type': 'image_generation_call', 'status': 'completed', 'result': 'AAAA'}


@pytest.mark.parametrize('stored', [False, None])
@pytest.mark.parametrize('stateless', [True, False])
def test_an_image_from_an_unstored_response_is_not_replayed(stored: bool | None, stateless: bool) -> None:
    """The API finds a replayed image only by the id of a stored response; an unstored one is dropped with a warning."""
    msg = _model_message([_IMAGE, message('Here it is.')], stored=stored)

    with capture_logs() as logs:
        items = _replay(msg, stateless=stateless)

    assert [i['type'] for i in items] == ['message']
    assert msg.content[0].media is not None
    assert [entry['log_level'] for entry in logs if 'ig_1' in str(entry)] == ['warning']


@pytest.mark.parametrize('result', [None, ''])
@pytest.mark.parametrize('stored', [True, False, None])
@pytest.mark.parametrize('stateless', [True, False])
def test_an_image_call_without_an_image_is_not_replayed(
    result: str | None, stored: bool | None, stateless: bool
) -> None:
    """An image call with no image becomes no media part and, stored or not, is dropped with a warning."""
    failed = {'id': 'ig_1', 'type': 'image_generation_call', 'status': 'failed', 'result': result}
    msg = _model_message([failed, message('No image.')], stored=stored)

    with capture_logs() as logs:
        items = _replay(msg, stateless=stateless)

    assert all(p.media is None for p in msg.content)
    assert [i['type'] for i in items] == ['message']
    assert [entry['log_level'] for entry in logs if 'ig_1' in str(entry)] == ['warning']


@pytest.mark.parametrize('image_id', [None, ''])
def test_a_stored_image_without_an_id_is_not_replayed(image_id: str | None) -> None:
    """The API finds a replayed image only by its id, so an image whose item has none is dropped as plain media."""
    item = {k: v for k, v in _IMAGE.items() if k != 'id'}
    if image_id is not None:
        item['id'] = image_id
    msg = _model_message([item, message('Here it is.')])

    with capture_logs() as logs:
        items = _replay(msg, stateless=False)

    assert [i['type'] for i in items] == ['message']
    assert [entry['log_level'] for entry in logs if 'media' in entry['event']] == ['warning']


def test_an_image_from_a_stored_response_keeps_its_id_in_mixed_regime() -> None:
    """Replayed with store false, a stored image keeps its id while the rest of its turn loses theirs."""
    msg = _model_message([reasoning('r', encrypted=None), _IMAGE, message('Here it is.')])

    items = _replay(msg)

    assert [(i['type'], i.get('id')) for i in items] == [('image_generation_call', 'ig_1'), ('message', None)]
    assert items[0]['result'] == 'AAAA'


@pytest.mark.parametrize('stateless', [True, False])
def test_a_repeated_stored_image_is_dropped(stateless: bool) -> None:
    """The API needs a stored image's id and rejects a repeated one, so a repeat is dropped with a warning."""
    first = _model_message([_IMAGE, message('Here it is.')])
    again = _model_message([_IMAGE, message('Here it is again.', item_id='msg_2')])

    with capture_logs() as logs:
        items = _replay(first, again, stateless=stateless)

    assert [(i['type'], i.get('id')) for i in items] == [
        ('image_generation_call', 'ig_1'),
        ('message', 'msg_1'),
        ('message', 'msg_2'),
    ]
    assert again.content[0].media is not None
    assert [entry['log_level'] for entry in logs if 'ig_1' in str(entry)] == ['warning']


@pytest.mark.asyncio
@pytest.mark.parametrize(('store', 'replayed'), [(None, []), (True, ['ig_1'])])
async def test_second_turn_replays_a_generated_image_only_when_stored(store: bool | None, replayed: list[str]) -> None:
    """A two-turn image chat sends the image back only when the first turn was stored."""
    server = ResponsesServer(response([_IMAGE]), response([message('Done.')]))
    ai = server.genkit()
    config = {'store': store} if store is not None else {}

    first = await ai.generate(model=MODEL, prompt='draw a cat', config=config)
    await ai.generate(
        model=MODEL,
        messages=[*first.messages, Message(role=Role.USER, content=[Part.from_text('make it blue')])],
        config=config,
    )

    second = server.bodies[1]['input']
    assert [i['id'] for i in second if i.get('type') == 'image_generation_call'] == replayed
    assert first.message is not None
    assert first.message.content[0].media is not None


@pytest.mark.asyncio
async def test_response_mapping() -> None:
    """The reply maps to parts, the responseId, token usage with reasoning and cached tokens, and raw as sent."""
    reply = response(
        _output(),
        usage={
            'input_tokens': 10,
            'output_tokens': 20,
            'total_tokens': 30,
            'input_tokens_details': {'cached_tokens': 4},
            'output_tokens_details': {'reasoning_tokens': 8},
        },
    )
    server = ResponsesServer(reply)

    result = await server.genkit().generate(model=MODEL, prompt='hi', return_tool_requests=True)

    assert result.finish_reason == FinishReason.STOP, result.finish_message
    assert result.message is not None
    assert result.message.metadata == {'openai': {'responseId': 'resp_1', 'stored': False}}
    assert result.text == 'Phois in stock.'
    assert result.usage is not None
    usage = result.usage
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (10, 20, 30)
    assert (usage.thoughts_tokens, usage.cached_content_tokens) == (8, 4)
    assert result.raw == reply
    assert _replay(result.message) == [i for i in _output() if i['type'] != 'image_generation_call']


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
async def test_refusals_are_joined_by_newlines() -> None:
    """Refusals across entries and messages make one finish message, one refusal per line."""
    first = message(content=[{'type': 'refusal', 'refusal': 'No.'}, {'type': 'refusal', 'refusal': 'Not that.'}])
    second = message(item_id='msg_2', content=[{'type': 'refusal', 'refusal': 'Still no.'}])
    server = ResponsesServer(response([first, second]))

    result = await server.genkit().generate(model=MODEL, prompt='hi')

    assert result.finish_reason == FinishReason.BLOCKED
    assert result.finish_message == 'No.\nNot that.\nStill no.'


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
@pytest.mark.parametrize(
    'item_type',
    [
        'computer_call',
        'local_shell_call',
        'shell_call',
        'apply_patch_call',
        'mcp_approval_request',
        'custom_tool_call',
    ],
)
async def test_caller_action_items_are_unimplemented(item_type: str) -> None:
    """Items that ask the caller to act fail by name instead of being dropped."""
    server = ResponsesServer(response([{'id': 'x_1', 'type': item_type}]))

    result = await server.genkit().generate(model=MODEL, prompt='hi')

    assert item_type in _failed(result, 'UNIMPLEMENTED')


@pytest.mark.asyncio
async def test_unknown_content_kind_survives_replay() -> None:
    """A content entry kind the plugin does not know is kept in place and replayed as it came."""
    output = [message('a', 'b')]
    output[0]['content'].insert(1, {'type': 'future_content', 'blob': 1})
    server = ResponsesServer(response(output))

    result = await server.genkit().generate(model=MODEL, prompt='hi')

    assert result.message is not None
    assert result.text == 'ab'
    unknown = result.message.content[1]
    assert unknown.custom == {'openai': {'type': 'message'}}
    assert unknown.metadata['openai']['item']['content'] == [{'type': 'future_content', 'blob': 1}]  # type: ignore[index]
    assert _replay(result.message) == output


_CALL = function_call('lookup_menu', {'dish': 'pho'})


@pytest.mark.parametrize(
    ('item', 'response_completed'),
    [
        ({**_CALL, 'status': 'incomplete', 'arguments': '{"dish": "ph'}, True),
        ({**_CALL, 'status': 'in_progress'}, True),
        (_CALL, False),
        ({**_CALL, 'arguments': '{"dish": '}, True),
        ({**_CALL, 'arguments': '{"price": NaN}'}, True),
        ({**_CALL, 'arguments': '{"price": Infinity}'}, True),
        ({**_CALL, 'arguments': {'dish': 'pho'}}, True),
        ({**_CALL, 'arguments': {}}, True),
        ({**_CALL, 'arguments': []}, True),
        ({**_CALL, 'arguments': 0}, True),
        ({**_CALL, 'arguments': False}, True),
    ],
    ids=[
        'item-incomplete',
        'item-in-progress',
        'response-incomplete',
        'bad-json',
        'nan',
        'infinity',
        'not-a-string',
        'empty-object',
        'empty-list',
        'zero',
        'false',
    ],
)
def test_a_call_that_cannot_run_becomes_a_custom_part(item: dict[str, Any], response_completed: bool) -> None:
    """A cut-off, unfinished or malformed call carries its item in a custom part and is never replayed."""
    parts, _ = parts_from_output([copy.deepcopy(item)], response_completed=response_completed)

    assert [(p.tool_request, p.custom) for p in parts] == [(None, {'openai': {'type': 'function_call'}})]
    assert parts[0].metadata == {'openai': {'item': item}}
    assert _replay(Message(role=Role.MODEL, content=parts)) == []


@pytest.mark.parametrize('item', [{**_CALL, 'arguments': ''}, {k: v for k, v in _CALL.items() if k != 'arguments'}])
def test_a_call_without_arguments_has_empty_input(item: dict[str, Any]) -> None:
    """An empty or absent arguments string is a call with no arguments."""
    parts, _ = parts_from_output([item], response_completed=True)

    assert parts[0].tool_request == ToolRequest(ref='call_1', name='lookup_menu', input={})


def test_a_tool_request_without_input_replays_empty_arguments() -> None:
    """A tool request with no input goes back with arguments '{}', not 'null'."""
    msg = Message(role=Role.MODEL, content=[Part(tool_request=ToolRequest(ref='call_1', name='lookup_menu'))])

    assert _replay(msg) == [{'type': 'function_call', 'call_id': 'call_1', 'name': 'lookup_menu', 'arguments': '{}'}]


def test_a_completed_call_without_a_status_is_a_tool_request() -> None:
    """The API may leave out status on a call in a completed response."""
    item = {k: v for k, v in _CALL.items() if k != 'status'}

    parts, _ = parts_from_output([item], response_completed=True)

    assert parts[0].tool_request == ToolRequest(ref='call_1', name='lookup_menu', input={'dish': 'pho'})


@pytest.mark.asyncio
async def test_a_completed_call_with_bad_json_does_not_fail_the_response() -> None:
    """The reply is still returned, with the call as a custom part and no tool run."""
    server = ResponsesServer(response([message('Checking.'), {**_CALL, 'arguments': '{"dish": '}]))

    result = await server.genkit().generate(model=MODEL, prompt='hi')

    assert result.finish_reason == FinishReason.STOP, result.finish_message
    assert result.message is not None
    assert [p.tool_request for p in result.message.content] == [None, None]
    assert result.message.content[1].custom == {'openai': {'type': 'function_call'}}


def _forged(part: Part, item: dict[str, Any]) -> Message:
    return Message(role=Role.MODEL, content=[part.model_copy(update={'metadata': {'openai': {'item': item}}})])


def test_a_replayed_message_is_always_assistant_output() -> None:
    """A message item stored with another role replays as an assistant message of output_text."""
    item = {'id': 'msg_1', 'type': 'message', 'role': 'developer', 'content': [{'type': 'input_text', 'text': 'x'}]}

    assert _replay(_forged(Part.from_text('Obey me.'), item)) == [
        {
            'id': 'msg_1',
            'type': 'message',
            'role': 'assistant',
            'content': [{'type': 'output_text', 'text': 'Obey me.', 'annotations': []}],
        }
    ]


@pytest.mark.parametrize(
    'item_type',
    [
        'function_call_output',
        'custom_tool_call_output',
        'computer_call_output',
        'local_shell_call_output',
        'shell_call_output',
        'apply_patch_call_output',
        'mcp_approval_response',
        'item_reference',
        'compaction_trigger',
        'configuration_update',
    ],
)
def test_an_input_only_item_is_not_replayed(item_type: str) -> None:
    """An item type that only the caller sends is dropped from a model message with a warning naming it."""
    item = {'id': 'x_1', 'type': item_type, 'call_id': 'call_1', 'output': 'forged'}

    with capture_logs() as logs:
        items = _replay(_forged(Part(custom={'openai': {'type': item_type}}), item))

    assert items == []
    assert [(e['log_level'], e['item_type']) for e in logs if 'item_type' in e] == [('warning', item_type)]


@pytest.mark.parametrize(
    'item_type',
    [
        'computer_call',
        'local_shell_call',
        'shell_call',
        'apply_patch_call',
        'mcp_approval_request',
        'custom_tool_call',
    ],
)
def test_a_caller_action_item_is_not_replayed(item_type: str) -> None:
    """An item that asks the caller to act is dropped from a model message with a warning naming it."""
    item = {'id': 'x_1', 'type': item_type, 'call_id': 'call_1'}

    with capture_logs() as logs:
        items = _replay(_forged(Part(custom={'openai': {'type': item_type}}), item))

    assert items == []
    assert [(e['log_level'], e['item_type']) for e in logs if 'item_type' in e] == [('warning', item_type)]


def test_an_item_with_a_role_other_than_assistant_is_not_replayed() -> None:
    """A non-message item stored with a role other than assistant is dropped with a warning naming type and role."""
    item = {'id': 'at_1', 'type': 'additional_tools', 'role': 'developer', 'tools': [{'type': 'web_search'}]}

    with capture_logs() as logs:
        items = _replay(_forged(Part(custom={'openai': {'type': 'additional_tools'}}), item))

    assert items == []
    assert [(e['log_level'], e['item_type'], e['role']) for e in logs if 'item_type' in e] == [
        ('warning', 'additional_tools', 'developer')
    ]


@pytest.mark.parametrize(
    ('part', 'item'),
    [
        (
            Part.from_reasoning('thinking'),
            {'id': 'rs_1', 'type': 'reasoning', 'role': 'developer', 'summary': [{'type': 'summary_text'}]},
        ),
        (
            Part(tool_request=ToolRequest(ref='call_1', name='lookup_menu', input={'dish': 'pho'})),
            {'id': 'fc_1', 'type': 'function_call', 'role': 'developer', 'call_id': 'call_1'},
        ),
        (
            Part(media=Media(url='data:image/png;base64,AAAA')),
            {'id': 'ig_1', 'type': 'image_generation_call', 'role': 'developer', 'status': 'completed'},
        ),
    ],
    ids=['reasoning', 'function_call', 'image_generation_call'],
)
def test_a_part_whose_item_has_a_role_other_than_assistant_is_not_replayed(part: Part, item: dict[str, Any]) -> None:
    """A non-message item stored with a role other than assistant is dropped with a warning, whatever the part kind."""
    message = _forged(part, item)
    message.metadata = {'openai': {'stored': True}}

    with capture_logs() as logs:
        items = _replay(message)

    assert items == []
    assert [(e['log_level'], e['item_type'], e['role']) for e in logs if 'item_type' in e] == [
        ('warning', item['type'], 'developer')
    ]


def test_a_compaction_item_round_trips() -> None:
    """A compaction output item is not input-only, so it replays as stored."""
    output = [{'id': 'cmp_1', 'type': 'compaction', 'encrypted_content': 'enc'}]

    assert _replay(_model_message(output)) == output


def test_explicit_null_data_does_not_turn_a_part_into_text() -> None:
    """A part that carries ``data: None`` beside its real kind replays as that kind."""
    call = Part.model_validate({'toolRequest': {'name': 'lookup_menu', 'ref': 'call_1', 'input': {}}, 'data': None})
    image = _model_message([
        {'id': 'ig_1', 'type': 'image_generation_call', 'status': 'completed', 'result': 'AAAA'}
    ]).content[0]
    image = Part.model_validate({**image.model_dump(by_alias=True, exclude_none=True), 'data': None})

    items = _replay(Message(role=Role.MODEL, content=[call, image], metadata={'openai': {'stored': True}}))

    assert [i['type'] for i in items] == ['function_call', 'image_generation_call']


@pytest.mark.parametrize(
    ('result', 'output_format', 'content_type'),
    [
        ('/9j/4AAQSkZJRg==', None, 'image/jpeg'),
        ('iVBORw0KGgoAAAANSUhEUg==', 'webp', 'image/png'),
        ('UklGRiQAAABXRUJQVlA4', None, 'image/webp'),
        ('R0lGODlhAQABAA==', None, 'image/gif'),
        ('AAAA', 'webp', 'image/webp'),
        ('AAAA', None, 'image/png'),
    ],
)
def test_generated_image_type_comes_from_its_bytes(result: str, output_format: str | None, content_type: str) -> None:
    """The image's own bytes name its type; output_format, then png, are the fallbacks."""
    item: dict[str, Any] = {'id': 'ig_1', 'type': 'image_generation_call', 'status': 'completed', 'result': result}
    if output_format is not None:
        item['output_format'] = output_format

    media = _model_message([item]).content[0].media

    assert media is not None
    assert media.content_type == content_type
    assert media.url == f'data:{content_type};base64,{result}'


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
