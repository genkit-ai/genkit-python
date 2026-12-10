# Copyright 2025 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""``MultipartToolResponse`` construction, schema stamping, registry keys, and wrap_tool.

What ``await tool()`` and ``ai.generate`` hand back is pinned in
``tool_response_contract_test.py``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime

import pytest
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

from genkit import Genkit, Message, ModelResponse, Part
from genkit._ai._generate import CallScope, generate_action, to_tool_definition
from genkit._ai._tools import (
    MultipartToolResponse,
    as_multipart_tool_response,
    envelope_output_type,
    parts_to_wire,
)
from genkit._core._action import Action, create_action_key, parse_action_key
from genkit._core._error import ErrorReason, GenkitError
from genkit._core._model import GenerateActionOptions
from genkit._core._schema import to_json_schema
from genkit._core._tool import Tool
from genkit._core._typing import (
    FinishReason,
    MiddlewareRef,
)
from genkit.middleware import Middleware, MiddlewareContext, ToolHookParams
from genkit.plugin_api import ActionKind
from genkit.testing import define_scripted_model


def _png() -> Part:
    return Part.from_media('data:image/png;base64,abc', content_type='image/png')


WIRE_PNG = {'media': {'contentType': 'image/png', 'url': 'data:image/png;base64,abc'}}


def test_response_text_part_is_live() -> None:
    env = MultipartToolResponse(output={'ok': True}, content=[Part.from_text('lab camera')])
    assert parts_to_wire(env.content) == [{'text': 'lab camera'}]


def test_response_data_and_reasoning_parts_are_live() -> None:
    data = MultipartToolResponse(output={'ok': True}, content=[Part.from_data({'rows': [1]})])
    assert parts_to_wire(data.content) == [{'data': {'rows': [1]}}]
    thought = MultipartToolResponse(output={'ok': True}, content=[Part.from_reasoning('checking the label')])
    assert parts_to_wire(thought.content) == [{'reasoning': 'checking the label'}]
    res = MultipartToolResponse(
        output={'ok': True}, content=[Part.model_validate({'resource': {'uri': 'file://shot.png'}})]
    )
    assert parts_to_wire(res.content) == [{'resource': {'uri': 'file://shot.png'}}]


def test_returning_hollow_parts_is_invalid_part_naming_the_tool() -> None:
    hollow = MultipartToolResponse(output={'ok': True}, content=[Part.from_media('')])
    with pytest.raises(GenkitError) as ei:
        as_multipart_tool_response(hollow, tool_name='shot')
    assert ei.value.status == 'INVALID_ARGUMENT'
    assert ei.value.reason is ErrorReason.INVALID_PART
    assert ei.value.message == "Tool 'shot' content includes a part with no live payload."


def test_response_builds_the_envelope() -> None:
    env = MultipartToolResponse(output={'ok': True}, content=[_png()], metadata={'src': 'test'})
    assert isinstance(env, MultipartToolResponse)
    assert env.output == {'ok': True}
    assert env.content is not None
    assert env.metadata == {'src': 'test'}


def test_response_without_parts_is_output_only() -> None:
    env = MultipartToolResponse(output={'ok': True})
    assert env.output == {'ok': True}
    assert env.content is None


def test_response_wraps_a_bare_media_part() -> None:
    env = MultipartToolResponse(output={'ok': True}, content=[_png()])
    assert env.content is not None
    assert len(env.content) == 1
    assert parts_to_wire(env.content) == [WIRE_PNG]


def test_response_rejects_bare_part() -> None:
    with pytest.raises(GenkitError) as ei:
        MultipartToolResponse(output={'ok': True}, content=_png())  # type: ignore[arg-type]
    assert ei.value.status == 'INVALID_ARGUMENT'
    assert ei.value.reason is ErrorReason.INVALID_PART
    assert ei.value.message == 'MultipartToolResponse content must be a list of Parts, got Part.'
    assert 'INVALID_PART' not in ei.value.message


def test_response_rejects_non_part_parts() -> None:
    with pytest.raises(GenkitError) as ei:
        MultipartToolResponse(output={'ok': True}, content='not-a-part')  # type: ignore[arg-type]
    assert ei.value.status == 'INVALID_ARGUMENT'
    assert ei.value.reason is ErrorReason.INVALID_PART
    assert ei.value.message == 'MultipartToolResponse content must be a list of Parts, got str.'
    assert 'INVALID_PART' not in ei.value.message


class CamelOut(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)
    content_type: str
    taken_at: datetime


class Camera:
    pass


def test_returning_unserializable_part_data_is_invalid_argument_naming_the_tool() -> None:
    bad = MultipartToolResponse(output={'ok': True}, content=[Part.from_data({'cam': Camera()})])
    with pytest.raises(GenkitError) as ei:
        as_multipart_tool_response(bad, tool_name='shot')
    assert ei.value.status == 'INVALID_ARGUMENT'
    assert ei.value.message == "Tool 'shot' content is not JSON-serializable."
    assert 'content' in ei.value.message


def test_define_tool_registers_single_tool_v2_with_declared_schema() -> None:
    """The tool registers as a single tool.v2 action whose output_schema is its declared return type."""
    ai = Genkit()

    @ai.tool(name='weather')
    async def weather(city: str) -> str:
        return f'Sunny in {city}'

    assert weather.kind == ActionKind.TOOL_V2
    assert create_action_key(weather.kind, weather.name) == '/tool.v2/weather'
    assert weather.output_schema == {'type': 'string'}
    assert weather.metadata['outputSchema'] == {'type': 'string'}
    assert 'originalOutputSchema' not in weather.metadata


def test_bare_envelope_annotation_has_no_inner_schema() -> None:
    ai = Genkit()

    @ai.tool(name='shot')
    async def shot() -> MultipartToolResponse:
        return MultipartToolResponse(output={'ok': True})

    assert shot.output_schema is None
    assert shot.metadata.get('outputSchema') is None
    assert 'originalOutputSchema' not in shot.metadata
    assert shot.definition().output_schema is None


def test_output_schema_reflects_declared_schema_and_override() -> None:
    """``output_schema`` holds the declared schema directly and can be overridden (e.g. MCP tools)."""
    ai = Genkit()

    @ai.tool(name='typed_shot')
    async def typed_shot() -> MultipartToolResponse[CamelOut]:
        return MultipartToolResponse(
            output=CamelOut(content_type='image/png', taken_at=datetime(2026, 8, 25, 12, 0)),
        )

    camel_schema = to_json_schema(CamelOut)
    assert typed_shot.output_schema == camel_schema
    assert typed_shot.metadata['outputSchema'] == camel_schema
    assert typed_shot.definition().output_schema == camel_schema

    @ai.tool(name='mcp_like')
    async def mcp_like() -> MultipartToolResponse:
        return MultipartToolResponse(output={'temperature_c': 21.5})

    declared: dict[str, object] = {
        'type': 'object',
        'properties': {'temperature_c': {'type': 'number'}},
        'required': ['temperature_c'],
    }
    assert mcp_like.output_schema is None
    mcp_like.output_schema = declared
    assert mcp_like.output_schema == declared
    assert mcp_like.metadata['outputSchema'] == declared
    assert mcp_like.definition().output_schema == declared

    mcp_like.output_schema = None
    assert mcp_like.output_schema is None
    assert mcp_like.metadata.get('outputSchema') is None
    assert mcp_like.definition().output_schema is None

    async def echo_fn(x: str) -> str:
        return x

    raw_handle = Tool.from_action(Action(name='echo', kind=ActionKind.TOOL_V2, fn=echo_fn))
    assert raw_handle.output_schema == {'type': 'string'}
    assert raw_handle.definition().output_schema == {'type': 'string'}


def test_to_tool_definition_uses_declared_output_schema() -> None:
    """The model and action manifest both see the declared output schema directly."""
    ai = Genkit()

    @ai.tool(name='weather')
    async def weather(city: str) -> str:
        return f'Sunny in {city}'

    defined = to_tool_definition(weather)
    assert defined.output_schema == {'type': 'string'}
    assert weather.output_schema == {'type': 'string'}

    @ai.tool(name='shot')
    async def shot() -> MultipartToolResponse:
        return MultipartToolResponse(output={'ok': True})

    assert to_tool_definition(shot).output_schema is None

    async def echo_fn(x: str) -> str:
        return x

    raw = Action(name='echo', kind=ActionKind.TOOL_V2, fn=echo_fn, metadata={'name': 'echo'})
    assert to_tool_definition(raw).output_schema == {'type': 'string'}


@pytest.mark.asyncio
async def test_pydantic_return_dumps_json_aliases() -> None:
    ai = Genkit()

    @ai.tool(name='shot')
    async def shot() -> CamelOut:
        return CamelOut(content_type='image/png', taken_at=datetime(2026, 8, 25, 12, 0))

    out = (await shot.run()).response
    assert isinstance(out.output, CamelOut)
    assert out.model_dump(by_alias=True, exclude_none=True, mode='json') == {
        'output': {'contentType': 'image/png', 'takenAt': '2026-08-25T12:00:00'},
    }
    assert as_multipart_tool_response(out, tool_name='shot').output == {
        'contentType': 'image/png',
        'takenAt': '2026-08-25T12:00:00',
    }


@pytest.mark.asyncio
async def test_response_metadata_datetime_is_json() -> None:
    ai = Genkit()

    @ai.tool(name='shot')
    async def shot() -> MultipartToolResponse:
        return MultipartToolResponse(output={'ok': True}, metadata={'when': datetime(2026, 8, 25, 12, 0)})

    out = (await shot.run()).response
    assert out.model_dump(by_alias=True, exclude_none=True, mode='json')['metadata'] == {'when': '2026-08-25T12:00:00'}
    assert as_multipart_tool_response(out, tool_name='shot').metadata == {'when': '2026-08-25T12:00:00'}


@pytest.mark.asyncio
async def test_response_pydantic_output_plus_media() -> None:
    ai = Genkit()

    @ai.tool(name='shot')
    async def shot() -> MultipartToolResponse:
        return MultipartToolResponse(
            output=CamelOut(content_type='image/png', taken_at=datetime(2026, 8, 25, 12, 0)),
            content=[_png()],
        )

    out = (await shot.run()).response
    assert out.model_dump(by_alias=True, exclude_none=True, mode='json') == {
        'output': {'contentType': 'image/png', 'takenAt': '2026-08-25T12:00:00'},
        'content': [WIRE_PNG],
    }
    wire = as_multipart_tool_response(out, tool_name='shot')
    assert wire.output == {'contentType': 'image/png', 'takenAt': '2026-08-25T12:00:00'}
    assert parts_to_wire(wire.content) == [WIRE_PNG]


@pytest.mark.asyncio
async def test_unserializable_metadata_is_invalid_argument() -> None:
    ai = Genkit()

    @ai.tool(name='shot')
    async def shot() -> MultipartToolResponse:
        return MultipartToolResponse(output={'ok': True}, metadata={'cam': Camera()})

    with pytest.raises(GenkitError) as ei:
        await shot()
    assert ei.value.status == 'INVALID_ARGUMENT'
    assert 'shot' in ei.value.message
    assert 'metadata' in ei.value.message


async def _tools_sent_to_model(ai: Genkit, tool_name: str, *, tool_input: dict | None = None) -> list:
    pm, _ = define_scripted_model(ai)
    pm.responses.append(
        ModelResponse(
            finish_reason=FinishReason.STOP,
            message=Message.model_validate({
                'role': 'model',
                'content': [{'toolRequest': {'ref': 't1', 'name': tool_name, 'input': tool_input or {}}}],
            }),
        )
    )
    pm.responses.append(
        ModelResponse(
            finish_reason=FinishReason.STOP,
            message=Message.model_validate({'role': 'model', 'content': [{'text': 'ok'}]}),
        )
    )
    await generate_action(
        CallScope(ai),
        GenerateActionOptions(
            model='scriptedModel',
            messages=[Message.model_validate({'role': 'user', 'content': [{'text': 'go'}]})],
            tools=[tool_name],
        ),
    )
    assert pm.last_request is not None
    assert pm.last_request.tools
    return pm.last_request.tools


class ShotIn(BaseModel):
    city: str


class ShotOut(BaseModel):
    ok: bool
    label: str


def test_envelope_output_type_reads_pydantic_generic_args() -> None:
    from typing import Any

    assert envelope_output_type(MultipartToolResponse[ShotOut]) is ShotOut
    assert envelope_output_type(MultipartToolResponse) is Any


@pytest.mark.asyncio
async def test_input_schema_override_is_what_the_model_sees() -> None:
    ai = Genkit()

    @ai.tool(name='shot', input_schema=ShotIn)
    async def shot(inp: dict) -> dict:  # noqa: ARG001
        return {'ok': True}

    tools = await _tools_sent_to_model(ai, 'shot', tool_input={'city': 'Austin'})
    assert tools[0].input_schema == to_json_schema(ShotIn)


@pytest.mark.asyncio
async def test_unserializable_tool_output_is_invalid_argument() -> None:
    ai = Genkit()
    pm, _ = define_scripted_model(ai)
    ran = False

    @ai.tool(name='screenshot')
    async def screenshot(_: dict) -> object:  # noqa: ARG001
        nonlocal ran
        ran = True
        return Camera()

    pm.responses.append(
        ModelResponse(
            finish_reason=FinishReason.STOP,
            message=Message.model_validate({
                'role': 'model',
                'content': [{'toolRequest': {'ref': 's1', 'name': 'screenshot', 'input': {}}}],
            }),
        )
    )

    response = await generate_action(
        CallScope(ai),
        GenerateActionOptions(
            model='scriptedModel',
            messages=[Message.model_validate({'role': 'user', 'content': [{'text': 'snap'}]})],
            tools=['screenshot'],
        ),
    )
    assert ran
    assert response.finish_reason == FinishReason.FAILED
    assert response.finish_message is not None
    assert 'screenshot' in response.finish_message
    assert 'not JSON-serializable' in response.finish_message
    assert response.message is None
    assert response.error is not None
    assert response.error.status == 'INVALID_ARGUMENT'
    assert response.error.reason is ErrorReason.TOOL_FAILED
    assert [message.role for message in response.messages] == ['user']


@pytest.mark.asyncio
async def test_tool_registers_only_under_tool_v2() -> None:
    """``@ai.tool`` stores a single action at /tool.v2/<name> and does not register /tool/<name>."""
    ai = Genkit()

    @ai.tool(name='weather')
    async def weather(city: str) -> str:
        return f'Sunny in {city}'

    assert parse_action_key('/tool.v2/weather') == (ActionKind.TOOL_V2, 'weather')
    with pytest.raises(ValueError, match='Invalid action kind: `tool`'):
        parse_action_key('/tool/weather')

    assert await ai._registry.resolve_action(ActionKind.TOOL_V2, 'weather') is weather
    assert await ai._registry.resolve_action_by_key('/tool.v2/weather') is weather
    with pytest.raises(ValueError, match='Invalid action kind: `tool`'):
        await ai._registry.resolve_action_by_key('/tool/weather')
    assert await ai.lookup_tool('weather') is weather


@pytest.mark.asyncio
async def test_wrap_tool_can_substitute_a_response() -> None:
    ai = Genkit()
    pm, _ = define_scripted_model(ai)

    @ai.middleware(name='deny_mw')
    class DenyMW(Middleware):
        async def wrap_tool(
            self,
            params: ToolHookParams,
            ctx: MiddlewareContext,
            next_fn: Callable[[ToolHookParams, MiddlewareContext], Awaitable[MultipartToolResponse]],
        ) -> MultipartToolResponse:
            return MultipartToolResponse(output='denied')

    @ai.tool(name='weather')
    async def weather(_: dict) -> str:  # noqa: ARG001
        return 'Sunny'

    pm.responses.append(
        ModelResponse(
            finish_reason=FinishReason.STOP,
            message=Message.model_validate({
                'role': 'model',
                'content': [{'toolRequest': {'ref': 'w1', 'name': 'weather', 'input': {}}}],
            }),
        )
    )
    pm.responses.append(
        ModelResponse(
            finish_reason=FinishReason.STOP,
            message=Message.model_validate({'role': 'model', 'content': [{'text': 'ok'}]}),
        )
    )

    res = await generate_action(
        CallScope(ai),
        GenerateActionOptions(
            model='scriptedModel',
            messages=[Message.model_validate({'role': 'user', 'content': [{'text': 'wx'}]})],
            tools=['weather'],
            use=[MiddlewareRef(name='deny_mw')],
        ),
    )
    tool_msg = next(m for m in res.messages if m.role == 'tool')
    denied = tool_msg.content[0].tool_response
    assert denied is not None
    assert denied.output == 'denied'


@pytest.mark.asyncio
async def test_wrap_tool_receives_the_model_tool_request_part() -> None:
    """wrap_tool sees the same Part the model put on the message."""
    seen: list[Part] = []
    ai = Genkit()
    pm, _ = define_scripted_model(ai)

    @ai.middleware(name='capture_mw')
    class CaptureMW(Middleware):
        async def wrap_tool(
            self,
            params: ToolHookParams,
            ctx: MiddlewareContext,
            next_fn: Callable[[ToolHookParams, MiddlewareContext], Awaitable[MultipartToolResponse]],
        ) -> MultipartToolResponse:
            seen.append(params.tool_request_part)
            return await next_fn(params, ctx)

    @ai.tool(name='weather')
    async def weather(_: dict) -> str:  # noqa: ARG001
        return 'Sunny'

    pm.responses.append(
        ModelResponse(
            finish_reason=FinishReason.STOP,
            message=Message.model_validate({
                'role': 'model',
                'content': [{'toolRequest': {'ref': 'w1', 'name': 'weather', 'input': {}}}],
            }),
        )
    )
    pm.responses.append(
        ModelResponse(
            finish_reason=FinishReason.STOP,
            message=Message.model_validate({'role': 'model', 'content': [{'text': 'ok'}]}),
        )
    )

    res = await generate_action(
        CallScope(ai),
        GenerateActionOptions(
            model='scriptedModel',
            messages=[Message.model_validate({'role': 'user', 'content': [{'text': 'wx'}]})],
            tools=['weather'],
            use=[MiddlewareRef(name='capture_mw')],
        ),
    )
    assert len(seen) == 1
    assert type(seen[0]) is Part
    assert seen[0].tool_request is not None
    assert seen[0].tool_request.name == 'weather'
    assert seen[0].tool_request.ref == 'w1'
    assert res.message is not None
    assert res.messages[-1] == res.message
    assert [m.role for m in res.messages] == ['user', 'model', 'tool', 'model']
    assert res.text == 'ok'
