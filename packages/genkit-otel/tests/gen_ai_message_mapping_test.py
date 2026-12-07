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

import json

from genkit_otel._gen_ai_message_mapping import (
    map_message,
    map_output_message,
    map_part,
    map_role,
    normalize_messages,
    resolve_response_message,
)

from genkit import FinishReason, Message, ModelResponse, Part, Role


def test_map_role_remaps_model_to_assistant() -> None:
    assert map_role(Role.MODEL) == 'assistant'
    assert map_role(Role.USER) == 'user'
    assert map_role(Role.TOOL) == 'tool'
    assert map_role(Role.SYSTEM) == 'system'


def test_map_role_passes_through_others() -> None:
    assert map_role(Role.USER) == 'user'


def test_map_text_part() -> None:
    assert map_part(Part.from_text('hi')) == {'type': 'text', 'content': 'hi'}


def test_map_tool_request_part() -> None:
    part = Part.from_tool_request('weather', input={'city': 'sf'}, ref='call_1')
    assert map_part(part) == {
        'type': 'tool_call',
        'id': 'call_1',
        'name': 'weather',
        'arguments': {'city': 'sf'},
    }


def test_map_tool_response_part() -> None:
    part = Part.from_tool_response('weather', output={'temp': 20}, ref='call_1')
    assert map_part(part) == {
        'type': 'tool_call_response',
        'id': 'call_1',
        'response': {'temp': 20},
    }


def test_map_tool_response_part_content_only() -> None:
    long_b64 = 'A' * 200
    part = Part.from_tool_response(
        'screenshot',
        output=None,
        ref='call_2',
        content=[
            Part.from_text('captured'),
            Part.from_media(f'data:image/png;base64,{long_b64}', content_type='image/png'),
        ],
    )
    assert map_part(part) == {
        'type': 'tool_call_response',
        'id': 'call_2',
        'response': [
            {'type': 'text', 'content': 'captured'},
            {
                'type': 'media',
                'content': 'data:image/png;base64,<omitted 200 bytes>',
                'content_type': 'image/png',
            },
        ],
    }


def test_map_tool_response_part_output_and_content() -> None:
    part = Part.from_tool_response(
        'chart',
        output={'status': 'ok'},
        ref='call_3',
        content=[Part.from_text('caption')],
    )
    assert map_part(part) == {
        'type': 'tool_call_response',
        'id': 'call_3',
        'response': {
            'output': {'status': 'ok'},
            'content': [{'type': 'text', 'content': 'caption'}],
        },
    }


def test_map_tool_response_part_empty_content_keeps_output() -> None:
    part = Part.from_tool_response('weather', output={'temp': 20}, ref='call_4', content=[])
    assert map_part(part) == {
        'type': 'tool_call_response',
        'id': 'call_4',
        'response': {'temp': 20},
    }


def test_normalize_splits_system_instructions() -> None:
    result = normalize_messages([
        Message(role=Role.SYSTEM, content=[Part.from_text('Be helpful')]),
        Message(role=Role.USER, content=[Part.from_text('Hi')]),
        Message(role=Role.MODEL, content=[Part.from_text('Hello')]),
    ])
    assert result.system_instructions == [{'type': 'text', 'content': 'Be helpful'}]
    assert result.messages == [
        {'role': 'user', 'parts': [{'type': 'text', 'content': 'Hi'}]},
        {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Hello'}]},
    ]


def test_map_output_message_attaches_finish_reason() -> None:
    message = Message(role=Role.MODEL, content=[Part.from_text('Done')])
    result = map_output_message(message, 'stop')
    assert result['role'] == 'assistant'
    assert result['finish_reason'] == 'stop'
    assert result['parts'] == [{'type': 'text', 'content': 'Done'}]


def test_map_part_opaque_fallback_is_json() -> None:
    part = Part(custom={'foo': 'bar', 'n': 1})
    mapped = map_part(part)
    assert mapped['type'] == 'text'
    assert json.loads(mapped['content']) == {'custom': {'foo': 'bar', 'n': 1}}


def test_map_tool_response_preserves_non_dict_content_items() -> None:
    part = {
        'toolResponse': {
            'ref': 'call_raw',
            'name': 'echo',
            'content': ['raw string', 42],
        }
    }
    assert map_part(part) == {
        'type': 'tool_call_response',
        'id': 'call_raw',
        'response': [
            {'type': 'text', 'content': 'raw string'},
            {'type': 'text', 'content': '42'},
        ],
    }


def test_map_part_unknown_with_non_json_serializable_value_does_not_crash() -> None:
    class _Opaque:
        def __str__(self) -> str:
            return 'opaque-value'

    mapped = map_part({'custom': {'obj': _Opaque(), 'raw': b'bytes'}})
    assert mapped['type'] == 'text'
    assert json.loads(mapped['content']) == {'custom': {'obj': 'opaque-value', 'raw': "b'bytes'"}}


def test_resolve_prefers_top_level_message() -> None:
    response = ModelResponse(
        finish_reason=FinishReason.STOP,
        message=Message(role=Role.MODEL, content=[Part.from_text('top')]),
    )
    message = resolve_response_message(response)
    assert message is not None
    assert map_message(message)['parts'] == [{'type': 'text', 'content': 'top'}]


def test_resolve_returns_none_when_neither_present() -> None:
    response = ModelResponse(finish_reason=FinishReason.STOP)
    assert resolve_response_message(response) is None
