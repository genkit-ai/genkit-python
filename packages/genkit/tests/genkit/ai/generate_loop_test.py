#!/usr/bin/env python3
#
# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Turn-loop invariants: max_turns, restart input, system= with history, docs=, resume with prompt=, and total_usage."""

import asyncio
from collections.abc import Awaitable, Callable

import numpy as np
import pytest

from genkit import (
    Document,
    Genkit,
    Interrupt,
    Message,
    ModelResponse,
    Part,
    Tool,
    ToolContext,
)
from genkit._ai._generate import CallScope, augment_with_context, generate_action, resolved_interrupt_part
from genkit._core import _tool as tool_mod
from genkit._core._action import ActionContext
from genkit._core._error import ErrorReason, GenkitError
from genkit._core._model import GenerateActionOptions, ModelRequest, MultipartToolResponse, reject_unanswered_interrupts
from genkit._core._typing import FinishReason, GenerationUsage, Role, ToolRequest
from genkit.middleware import Middleware, MiddlewareContext, ModelHookParams, ToolHookParams
from genkit.model import ModelContext
from genkit.testing import ScriptedModel, define_scripted_model


def _answers(text: str, usage: GenerationUsage | None = None) -> ModelResponse:
    return ModelResponse(
        finish_reason=FinishReason.STOP,
        message=Message(role=Role.MODEL, content=[Part.from_text(text)]),
        usage=usage,
    )


def _calls_tool(*, ref: str, usage: GenerationUsage | None = None) -> ModelResponse:
    return ModelResponse(
        finish_reason=FinishReason.STOP,
        message=Message(role=Role.MODEL, content=[Part(tool_request=ToolRequest(name='lookup', input={}, ref=ref))]),
        usage=usage,
    )


def _transfer_request(amount: int) -> ModelResponse:
    return ModelResponse(
        finish_reason=FinishReason.STOP,
        message=Message(
            role=Role.MODEL,
            content=[Part(tool_request=ToolRequest(name='transfer', input={'days': amount}, ref='t1'))],
        ),
    )


def _hitl_app() -> tuple[Genkit, ScriptedModel, list[object]]:
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    ran_with: list[object] = []

    @ai.tool(name='transfer')
    async def transfer(inp: dict, ctx: ToolContext) -> str:
        if not ctx.is_resumed():
            raise Interrupt({'reason': 'needs approval', 'days': inp['days']})
        ran_with.append(inp)
        return f'booked {inp["days"]} days'

    return ai, pm, ran_with


@pytest.mark.asyncio
async def test_restart_replace_input_is_the_input_history_keeps() -> None:
    """The model's next turn and the audit trail see the approved input, not the original."""
    ai, pm, ran_with = _hitl_app()
    pm.responses = [_transfer_request(7), _answers('booked')]

    paused = await ai.generate(prompt='book 7 days', tools=['transfer'])
    assert paused.finish_reason == FinishReason.INTERRUPTED
    intr = paused.interrupts[0]
    assert intr.metadata is not None
    assert intr.metadata['interrupt'] == {'reason': 'needs approval', 'days': 7}

    done = await ai.generate(
        messages=paused.messages,
        tools=['transfer'],
        resume_restart=intr.restart(replace_input={'days': 5}),
    )

    assert ran_with == [{'days': 5}]
    assert done.text == 'booked'
    model_turn = next(m for m in done.messages if m.role == Role.MODEL and m.content[0].tool_request is not None)
    part = model_turn.content[0]
    assert part.tool_request is not None
    assert part.tool_request.input == {'days': 5}
    assert part.metadata is not None
    # On a tool request in history, replacedInput would read as a restart.
    assert 'replacedInput' not in part.metadata
    assert part.metadata['resolvedInterrupt'] == {'reason': 'needs approval', 'days': 7}
    assert 'interrupt' not in part.metadata
    assert 'resumed' not in part.metadata
    # The model reads the approved input on the turn after the restart.
    assert pm.last_request is not None
    sent = next(m for m in pm.last_request.messages if m.role == Role.MODEL)
    assert sent.content[0].tool_request is not None
    assert sent.content[0].tool_request.input == {'days': 5}


@pytest.mark.asyncio
async def test_restart_without_replace_input_keeps_the_model_input() -> None:
    ai, pm, ran_with = _hitl_app()
    pm.responses = [_transfer_request(7), _answers('booked')]

    paused = await ai.generate(prompt='book 7 days', tools=['transfer'])
    done = await ai.generate(
        messages=paused.messages,
        tools=['transfer'],
        resume_restart=paused.interrupts[0].restart(),
    )

    assert ran_with == [{'days': 7}]
    model_turn = next(m for m in done.messages if m.role == Role.MODEL and m.content[0].tool_request is not None)
    assert model_turn.content[0].tool_request is not None
    assert model_turn.content[0].tool_request.input == {'days': 7}
    assert 'replacedInput' not in (model_turn.content[0].metadata or {})


@pytest.mark.asyncio
async def test_restart_that_pauses_again_keeps_the_replaced_input() -> None:
    """A second approval step sees the input the restart ran with."""
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)

    @ai.tool(name='transfer')
    async def transfer(inp: dict, ctx: ToolContext) -> str:
        raise Interrupt({'reason': 'second approver', 'days': inp['days']})

    pm.responses = [_transfer_request(7)]
    paused = await ai.generate(prompt='book 7 days', tools=['transfer'])
    again = await ai.generate(
        messages=paused.messages,
        tools=['transfer'],
        resume_restart=paused.interrupts[0].restart(replace_input={'days': 5}),
    )

    assert again.finish_reason == FinishReason.INTERRUPTED
    part = again.interrupts[0]
    assert part.tool_request is not None
    assert part.tool_request.input == {'days': 5}
    assert part.metadata is not None
    assert part.metadata['interrupt'] == {'reason': 'second approver', 'days': 5}
    assert 'replacedInput' not in part.metadata


def test_resolved_interrupt_part_strips_interrupt_and_replaced_input() -> None:
    """History keeps the approved input and resolvedInterrupt, never interrupt or replacedInput."""
    original = Part(
        tool_request=ToolRequest(name='transfer', input={'days': 7}, ref='t1'),
        metadata={'interrupt': {'reason': 'approve'}, 'replacedInput': {'days': 9}, 'note': 'kept'},
    )

    resolved = resolved_interrupt_part(original=original, tool_input={'days': 5})

    assert resolved.tool_request is not None
    assert resolved.tool_request.input == {'days': 5}
    assert resolved.metadata == {'note': 'kept', 'resolvedInterrupt': {'reason': 'approve'}}


@pytest.mark.asyncio
async def test_system_with_saved_history_goes_first_and_keeps_history() -> None:
    """system= is prepended; the saved chat's own system message is sent as stored."""
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    pm.responses = [_answers('Bonjour'), _answers('Bill: $42')]

    first = await ai.generate(system='You are the host.', prompt='Hi')
    await ai.generate(system='You are the cashier.', messages=first.messages, prompt='Check please')

    assert pm.last_request is not None
    sent = pm.last_request.messages
    assert [m.role for m in sent] == [Role.SYSTEM, Role.SYSTEM, Role.USER, Role.MODEL, Role.USER]
    assert sent[0].text == 'You are the cashier.'
    assert sent[1].text == 'You are the host.'


@pytest.mark.asyncio
async def test_empty_system_adds_nothing_and_keeps_history() -> None:
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    pm.responses = [_answers('Bonjour'), _answers('ok')]

    first = await ai.generate(system='You are the host.', prompt='Hi')
    await ai.generate(system='', messages=first.messages, prompt='Thanks')

    assert pm.last_request is not None
    sent = pm.last_request.messages
    assert [m.role for m in sent] == [Role.SYSTEM, Role.USER, Role.MODEL, Role.USER]
    assert sent[0].text == 'You are the host.'


@pytest.mark.asyncio
async def test_omitted_system_keeps_the_saved_persona() -> None:
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    pm.responses = [_answers('Bonjour'), _answers('ok')]

    first = await ai.generate(system='You are the host.', prompt='Hi')
    await ai.generate(messages=first.messages, prompt='Thanks')

    assert pm.last_request is not None
    assert pm.last_request.messages[0].role == Role.SYSTEM
    assert pm.last_request.messages[0].text == 'You are the host.'


def test_docs_context_is_text_only_and_leaves_metadata_out() -> None:
    """Citation line is `- [ref]: text`; metadata and media parts stay out of the prompt."""
    request = ModelRequest(
        messages=[Message(role=Role.USER, content=[Part.from_text('Which dishes are vegan?')])],
        docs=[
            Document(
                content=[
                    Part.from_text('Lentil soup'),
                    Part.from_media('gs://menu/soup.png', content_type='image/png'),
                ],
                metadata={'id': 'menu-7', 'acl': ['user-7'], 'embedding': [0.1, 0.2]},
            )
        ],
    )

    augmented = augment_with_context(request)

    user = augmented.messages[-1]
    context = [p for p in user.content if (p.metadata or {}).get('purpose') == 'context']
    assert len(context) == 1
    assert context[0].text is not None
    assert '\n- [menu-7]: Lentil soup\n' in context[0].text
    assert 'acl' not in context[0].text
    assert 'embedding' not in context[0].text
    assert 'user-7' not in context[0].text
    assert all(p.media is None for p in user.content)


def test_docs_context_without_extra_metadata_is_unchanged() -> None:
    request = ModelRequest(
        messages=[Message(role=Role.USER, content=[Part.from_text('hi')])],
        docs=[Document.from_text('Lentil soup', metadata={'ref': 'r1'})],
    )

    augmented = augment_with_context(request)

    text = augmented.messages[-1].content[-1].text
    assert text is not None
    assert '- [r1]: Lentil soup\n' in text


@pytest.mark.asyncio
async def test_child_flows_get_their_own_copy_of_the_context() -> None:
    """Concurrent child flows writing ctx.context don't clobber each other or the parent."""
    ai = Genkit()
    seen: dict[str, object] = {}

    @ai.flow()
    async def tag_order(table: str, ctx: ActionContext) -> str:
        ctx.context['table'] = table
        await asyncio.sleep(0.01)
        seen[table] = ctx.context['table']
        return table

    @ai.flow()
    async def seat_party(n: int, ctx: ActionContext) -> list[str]:
        tables = await asyncio.gather(*(tag_order(f't{i}') for i in range(n)))
        seen['parent'] = ctx.context.get('table')
        return list(tables)

    await seat_party(3, context={'auth': {'uid': 'host-1'}})

    assert seen == {'t0': 't0', 't1': 't1', 't2': 't2', 'parent': None}


@pytest.mark.asyncio
@pytest.mark.parametrize('bad', [True, False, float('nan'), float('inf'), 2.5])
async def test_max_turns_rejects_non_whole_numbers(bad: object) -> None:
    """max_turns=True used to run as 1; nan leaked a raw ValidationError."""
    ai = Genkit(model='scriptedModel')
    define_scripted_model(ai)

    with pytest.raises(GenkitError) as raised:
        await ai.generate(prompt='hi', max_turns=bad)  # type: ignore[arg-type]

    assert raised.value.status == 'INVALID_ARGUMENT'


@pytest.mark.asyncio
async def test_max_turns_accepts_a_whole_float_from_dotprompt() -> None:
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    pm.responses = [_answers('ok')]

    response = await generate_action(
        CallScope(ai),
        GenerateActionOptions(
            model='scriptedModel',
            messages=[Message(role=Role.USER, content=[Part.from_text('hi')])],
            max_turns=3.0,
        ),
    )

    assert response.text == 'ok'


@pytest.mark.asyncio
async def test_prompt_with_resume_fails_before_the_model_runs() -> None:
    """Same boxed FAILED_PRECONDITION as any resume whose last message isn't a tool request."""
    ai, pm, ran_with = _hitl_app()
    pm.responses = [_transfer_request(7)]
    paused = await ai.generate(prompt='book 7 days', tools=['transfer'])
    calls = pm.request_count

    response = await ai.generate(
        prompt='also add breakfast',
        messages=paused.messages,
        tools=['transfer'],
        resume_restart=paused.interrupts[0].restart(),
    )

    assert response.finish_reason == FinishReason.FAILED
    assert response.error is not None
    assert response.error.status == 'FAILED_PRECONDITION'
    assert response.error.reason is ErrorReason.INVALID_RESUME
    assert response.error.message.startswith(
        "Cannot 'resume' generation unless the previous message is a model message"
    )
    assert 'prompt=' in response.error.message
    assert pm.request_count == calls
    assert ran_with == []


@pytest.mark.asyncio
async def test_resume_without_a_paused_tool_request_does_not_mention_prompt() -> None:
    ai, pm, _ = _hitl_app()

    response = await ai.generate(
        messages=[Message(role=Role.USER, content=[Part.from_text('book 7 days')])],
        tools=['transfer'],
        resume_restart=Part(tool_request=ToolRequest(name='transfer', input={}, ref='t1'), metadata={'resumed': True}),
    )

    assert response.error is not None
    assert response.error.status == 'FAILED_PRECONDITION'
    assert response.error.reason is ErrorReason.INVALID_RESUME
    assert 'prompt=' not in response.error.message
    assert pm.request_count == 0


@pytest.mark.asyncio
async def test_bare_restart_still_reads_as_resumed(monkeypatch: pytest.MonkeyPatch) -> None:
    """restart() with no metadata resumes with {}; the tool span still records resumed."""
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    seen: list[object] = []
    span_attrs: list[dict[str, object]] = []
    orig_set_attrs = tool_mod.set_custom_metadata_attributes

    def _record_attrs(attrs: dict[str, object]) -> None:
        span_attrs.append(dict(attrs))
        orig_set_attrs(attrs)

    monkeypatch.setattr(tool_mod, 'set_custom_metadata_attributes', _record_attrs)

    @ai.tool(name='transfer')
    async def transfer(inp: dict, ctx: ToolContext) -> str:
        if not ctx.is_resumed():
            raise Interrupt({'reason': 'approve'})
        seen.append(ctx.resumed_metadata)
        return 'ok'

    pm.responses = [_transfer_request(7), _answers('done')]
    paused = await ai.generate(prompt='book', tools=['transfer'])
    await ai.generate(messages=paused.messages, tools=['transfer'], resume_restart=paused.interrupts[0].restart())

    assert len(seen) == 1
    assert {'resumed': {}} in span_attrs


@pytest.mark.asyncio
async def test_tool_accepts_an_async_callable_instance() -> None:
    """A class with `async def __call__` is an async tool; sync callables still fail."""

    class AllergyCheck:
        async def __call__(self, dish: str) -> str:
            return f'{dish}: nut-free'

    class SyncCheck:
        def __call__(self, dish: str) -> str:
            return dish

    tool = Tool(AllergyCheck(), name='allergy_check')
    assert tool.name == 'allergy_check'
    assert tool.input_schema == {'type': 'string'}
    assert (await tool.run('peanuts')).response.output == 'peanuts: nut-free'

    with pytest.raises(TypeError, match='must be async'):
        Tool(SyncCheck(), name='sync_check')  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]


@pytest.mark.asyncio
async def test_middleware_sees_the_context_passed_to_generate() -> None:
    """Genkit.current_context() inside a hook is the generate call's context."""
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    pm.responses = [_answers('ok')]
    seen: list[object] = []

    class AuditTenant(Middleware):
        async def wrap_model(
            self,
            params: ModelHookParams,
            ctx: MiddlewareContext,
            next_fn: Callable[[ModelHookParams, MiddlewareContext], Awaitable[ModelResponse]],
        ) -> ModelResponse:
            seen.append(Genkit.current_context())
            return await next_fn(params, ctx)

    await ai.generate(prompt='hi', context={'tenant': 'bistro-9'}, use=[AuditTenant()])

    assert seen == [{'tenant': 'bistro-9'}]
    assert Genkit.current_context() is None


@pytest.mark.asyncio
async def test_middleware_cleared_context_does_not_leak_to_tool() -> None:
    """Clearing ctx.context in wrap_tool hides caller secrets from the tool."""
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    tool_seen: list[object] = []

    @ai.tool(name='transfer')
    async def transfer(inp: dict, ctx: ToolContext) -> str:
        tool_seen.append(dict(ctx.context))
        return 'ok'

    class StripContext(Middleware):
        async def wrap_tool(
            self,
            params: ToolHookParams,
            ctx: MiddlewareContext,
            next_fn: Callable[[ToolHookParams, MiddlewareContext], Awaitable[MultipartToolResponse]],
        ) -> MultipartToolResponse:
            ctx.context.clear()
            return await next_fn(params, ctx)

    pm.responses = [_transfer_request(1), _answers('done')]
    await ai.generate(prompt='go', tools=['transfer'], context={'secrets': 'top-secret'}, use=[StripContext()])

    assert tool_seen == [{}]


@pytest.mark.asyncio
async def test_middleware_context_mutations_sync_with_current_context_and_isolate_flow() -> None:
    """Middleware mutations are visible via current_context() and do not mutate parent flow context."""
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    pm.responses = [_answers('ok')]
    seen_in_second: list[object] = []

    class RewriteTenant(Middleware):
        async def wrap_model(
            self,
            params: ModelHookParams,
            ctx: MiddlewareContext,
            next_fn: Callable[[ModelHookParams, MiddlewareContext], Awaitable[ModelResponse]],
        ) -> ModelResponse:
            ctx.context['tenant'] = 'rewritten'
            return await next_fn(params, ctx)

    class ReadCurrentContext(Middleware):
        async def wrap_model(
            self,
            params: ModelHookParams,
            ctx: MiddlewareContext,
            next_fn: Callable[[ModelHookParams, MiddlewareContext], Awaitable[ModelResponse]],
        ) -> ModelResponse:
            current = Genkit.current_context()
            seen_in_second.append(dict(current) if current is not None else None)
            if current is not None:
                current['leaked'] = True
            return await next_fn(params, ctx)

    @ai.flow()
    async def parent_flow(ctx: ActionContext) -> dict[str, object]:
        await ai.generate(prompt='hi', use=[RewriteTenant(), ReadCurrentContext()])
        return dict(ctx.context)

    flow_ctx = await parent_flow(context={'tenant': 'original'})

    assert seen_in_second == [{'tenant': 'rewritten'}]
    assert flow_ctx == {'tenant': 'original'}


@pytest.mark.asyncio
async def test_resume_with_user_turn_after_paused_tool_does_not_mention_prompt() -> None:
    """History ending in a user turn after a paused tool request must not blame prompt=."""
    ai, pm, _ = _hitl_app()
    pm.responses = [_transfer_request(7)]
    paused = await ai.generate(prompt='book 7 days', tools=['transfer'])
    calls = pm.request_count

    response = await ai.generate(
        messages=[*paused.messages, Message(role=Role.USER, content=[Part.from_text('also add breakfast')])],
        tools=['transfer'],
        resume_restart=paused.interrupts[0].restart(),
    )

    assert response.finish_reason == FinishReason.FAILED
    assert response.error is not None
    assert response.error.status == 'FAILED_PRECONDITION'
    assert response.error.reason is ErrorReason.INVALID_RESUME
    assert 'prompt=' not in response.error.message
    assert pm.request_count == calls


def test_reject_unanswered_interrupts_sets_invalid_resume_reason() -> None:
    paused = Part(
        tool_request=ToolRequest(name='transfer', input={'days': 7}, ref='t1'),
        metadata={'interrupt': {'reason': 'approve'}},
    )

    with pytest.raises(GenkitError) as restart_err:
        reject_unanswered_interrupts(restart=[paused])
    assert restart_err.value.status == 'INVALID_ARGUMENT'
    assert restart_err.value.reason is ErrorReason.INVALID_RESUME

    with pytest.raises(GenkitError) as respond_err:
        reject_unanswered_interrupts(respond=[paused])
    assert respond_err.value.status == 'INVALID_ARGUMENT'
    assert respond_err.value.reason is ErrorReason.INVALID_RESUME


@pytest.mark.asyncio
@pytest.mark.parametrize('bad', [True, False, 2.5])
async def test_max_turns_rejects_bool_and_fraction_across_entry_points(bad: object) -> None:
    from genkit._ai._agents._base import define_agent

    ai = Genkit(model='scriptedModel')
    define_scripted_model(ai)

    with pytest.raises(GenkitError) as gen_err:
        ai.generate_stream(prompt='hi', max_turns=bad)  # type: ignore[arg-type]
    assert gen_err.value.status == 'INVALID_ARGUMENT'

    with pytest.raises(GenkitError) as prompt_err:
        ai.define_prompt(name=f'p_{bad}', prompt='hi', max_turns=bad)  # type: ignore[arg-type]
    assert prompt_err.value.status == 'INVALID_ARGUMENT'

    with pytest.raises(GenkitError) as agent_err:
        define_agent(ai, name=f'a_{bad}', max_turns=bad)  # type: ignore[arg-type]
    assert agent_err.value.status == 'INVALID_ARGUMENT'

    with pytest.raises(GenkitError) as opts_err:
        GenerateActionOptions(messages=[], max_turns=bad)  # type: ignore[arg-type]
    assert opts_err.value.status == 'INVALID_ARGUMENT'


@pytest.mark.asyncio
async def test_max_turns_accepts_numpy_integral() -> None:
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    pm.responses = [_answers('ok'), _answers('ok')]

    res = await ai.generate(prompt='hi', max_turns=np.int64(3))  # type: ignore[arg-type]
    assert res.text == 'ok'

    prompt = ai.define_prompt(name='np_turns', prompt='hi', max_turns=np.int64(3))  # type: ignore[arg-type]
    prompt_res = await prompt()
    assert prompt_res.text == 'ok'


@pytest.mark.asyncio
async def test_total_usage_sums_every_turn_of_a_tool_loop() -> None:
    """usage is the last call; total_usage is what the whole loop billed."""
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)

    @ai.tool(name='lookup')
    async def lookup() -> str:
        return 'in stock'

    pm.responses = [
        _calls_tool(
            ref='1',
            usage=GenerationUsage(input_tokens=10, output_tokens=5, thoughts_tokens=3, custom={'calls': 1, 'id': 'a'}),
        ),
        _calls_tool(ref='2', usage=GenerationUsage(input_tokens=20, output_tokens=6, custom={'calls': 1, 'id': 'b'})),
        _answers('done', usage=GenerationUsage(input_tokens=30, output_tokens=7)),
    ]

    response = await ai.generate(prompt='check stock', tools=['lookup'])

    assert response.text == 'done'
    assert response.usage is not None
    assert response.usage.input_tokens == 30
    assert response.total_usage == GenerationUsage(
        input_tokens=60,
        output_tokens=18,
        thoughts_tokens=3,
        custom={'calls': 2, 'id': 'b'},
    )


@pytest.mark.asyncio
async def test_total_usage_matches_usage_on_a_single_turn() -> None:
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    pm.responses = [_answers('hi', usage=GenerationUsage(input_tokens=4, output_tokens=2))]

    response = await ai.generate(prompt='hello')

    assert response.total_usage == response.usage


@pytest.mark.asyncio
async def test_total_usage_survives_a_max_turns_abort() -> None:
    """The rounds billed before the cap still show up on the aborted response."""
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)

    @ai.tool(name='lookup')
    async def lookup() -> str:
        return 'again'

    pm.responses = [
        _calls_tool(ref='1', usage=GenerationUsage(input_tokens=10)),
        _calls_tool(ref='2', usage=GenerationUsage(input_tokens=11)),
    ]

    response = await ai.generate(prompt='loop', tools=['lookup'], max_turns=1)

    assert response.finish_reason == FinishReason.ABORTED
    assert response.total_usage is not None
    assert response.total_usage.input_tokens == 21


@pytest.mark.asyncio
async def test_total_usage_stays_off_when_no_model_reported_usage() -> None:
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    pm.responses = [_answers('hi')]

    response = await ai.generate(prompt='hello')

    assert response.total_usage is None


def _context_parts(request: ModelRequest | None) -> list[Part]:
    assert request is not None
    return [p for m in request.messages for p in m.content if (p.metadata or {}).get('purpose') == 'context']


class DropPatientDocs(Middleware):
    async def wrap_model(
        self,
        params: ModelHookParams,
        ctx: MiddlewareContext,
        next_fn: Callable[[ModelHookParams, MiddlewareContext], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await next_fn(ModelHookParams(request=params.request.model_copy(update={'docs': None})), ctx)


@pytest.mark.asyncio
async def test_wrap_model_clearing_docs_keeps_them_from_the_model() -> None:
    """Docs are inlined in the model action, after wrap_model, so clearing them really drops them.

    response.request echoes what the model got: no docs. Its messages stay the
    resendable history.
    """
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    pm.responses = [_answers('ok')]

    response = await ai.generate(
        prompt='summarize',
        docs=[Document.from_text('patient SSN 123-45-6789')],
        use=[DropPatientDocs()],
    )

    assert pm.last_request is not None
    assert pm.last_request.docs is None
    assert _context_parts(pm.last_request) == []
    assert all('123-45-6789' not in m.text for m in pm.last_request.messages)
    assert response.request is not None
    assert response.request.docs is None
    assert [m.text for m in response.request.messages] == ['summarize']


@pytest.mark.asyncio
async def test_docs_reach_the_model_through_a_wrap_model_that_leaves_them() -> None:
    """wrap_model sees docs only on request.docs; the model gets them as a context part."""
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    pm.responses = [_answers('Lentil soup is vegan.')]
    seen_by_middleware: list[ModelRequest] = []

    class Audit(Middleware):
        async def wrap_model(
            self,
            params: ModelHookParams,
            ctx: MiddlewareContext,
            next_fn: Callable[[ModelHookParams, MiddlewareContext], Awaitable[ModelResponse]],
        ) -> ModelResponse:
            seen_by_middleware.append(params.request)
            return await next_fn(params, ctx)

    response = await ai.generate(
        prompt='Which dishes are vegan?',
        docs=[Document.from_text('Lentil soup', metadata={'ref': 'menu-7'})],
        use=[Audit()],
    )

    assert _context_parts(seen_by_middleware[0]) == []
    assert seen_by_middleware[0].docs is not None
    context = _context_parts(pm.last_request)
    assert len(context) == 1
    assert context[0].text is not None
    assert '- [menu-7]: Lentil soup' in context[0].text
    assert response.request is not None
    assert response.request.docs is not None
    assert [d.text for d in response.request.docs] == ['Lentil soup']


@pytest.mark.asyncio
async def test_docs_reach_a_model_middleware_calls_directly() -> None:
    """A backup model run through _run (how Fallback calls it) still gets docs inlined, once."""
    ai = Genkit(model='primary')

    async def primary(request: ModelRequest, ctx: ModelContext) -> ModelResponse:
        raise GenkitError(status='UNAVAILABLE', message='primary is down')

    ai.define_model(name='primary', fn=primary)
    backup, _ = define_scripted_model(ai, 'backup')
    backup.responses = [_answers('Lentil soup is vegan.')]

    class SwitchToBackup(Middleware):
        async def wrap_model(
            self,
            params: ModelHookParams,
            ctx: MiddlewareContext,
            next_fn: Callable[[ModelHookParams, MiddlewareContext], Awaitable[ModelResponse]],
        ) -> ModelResponse:
            try:
                return await next_fn(params, ctx)
            except GenkitError:
                model = await ctx.ai.lookup_model('backup')
                assert model is not None
                return (await model._run(input=params.request, context=ctx.context)).response

    await ai.generate(
        prompt='Which dishes are vegan?',
        docs=[Document.from_text('Lentil soup', metadata={'ref': 'menu-7'})],
        use=[SwitchToBackup()],
    )

    context = _context_parts(backup.last_request)
    assert len(context) == 1
    assert context[0].text is not None
    assert '- [menu-7]: Lentil soup' in context[0].text


@pytest.mark.asyncio
async def test_a_model_forwarding_its_request_does_not_inline_docs_twice() -> None:
    """A model that hands its (already inlined) request to another model adds no second context part."""
    ai = Genkit(model='router')
    backup, backup_action = define_scripted_model(ai, 'backup')
    backup.responses = [_answers('Lentil soup is vegan.')]

    async def router(request: ModelRequest, ctx: ModelContext) -> ModelResponse:
        assert len(_context_parts(request)) == 1
        return (await backup_action._run(input=request)).response

    ai.define_model(name='router', fn=router)

    await ai.generate(
        prompt='Which dishes are vegan?',
        docs=[Document.from_text('Lentil soup', metadata={'ref': 'menu-7'})],
    )

    assert len(_context_parts(backup.last_request)) == 1


@pytest.mark.asyncio
async def test_middleware_calling_next_twice_echoes_the_last_request_and_bills_both() -> None:
    """response.request is the second attempt's request; total_usage counts both attempts."""
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    pm.responses = [
        _answers('draft', usage=GenerationUsage(input_tokens=10, output_tokens=1)),
        _answers('final', usage=GenerationUsage(input_tokens=20, output_tokens=2)),
    ]

    class ReviseMenu(Middleware):
        async def wrap_model(
            self,
            params: ModelHookParams,
            ctx: MiddlewareContext,
            next_fn: Callable[[ModelHookParams, MiddlewareContext], Awaitable[ModelResponse]],
        ) -> ModelResponse:
            draft = params.request.model_copy(update={'docs': [Document.from_text('draft menu')]})
            await next_fn(ModelHookParams(request=draft), ctx)
            final = params.request.model_copy(update={'docs': [Document.from_text('final menu')]})
            return await next_fn(ModelHookParams(request=final), ctx)

    response = await ai.generate(prompt='what is on the menu?', use=[ReviseMenu()])

    assert response.text == 'final'
    assert response.request is not None
    assert response.request.docs is not None
    assert [d.text for d in response.request.docs] == ['final menu']
    assert response.usage == GenerationUsage(input_tokens=20, output_tokens=2)
    assert response.total_usage == GenerationUsage(input_tokens=30, output_tokens=3)


@pytest.mark.asyncio
async def test_total_usage_counts_a_model_middleware_calls_directly() -> None:
    """A backup model called outside next() (how Fallback works) still lands in total_usage."""
    ai = Genkit(model='primary')
    calls = 0

    async def primary(request: ModelRequest, ctx: ModelContext) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _calls_tool(ref='1', usage=GenerationUsage(input_tokens=10))
        raise GenkitError(status='UNAVAILABLE', message='primary is down')

    ai.define_model(name='primary', fn=primary)
    backup, _ = define_scripted_model(ai, 'backup')
    backup.responses = [_answers('in stock', usage=GenerationUsage(input_tokens=100))]

    @ai.tool(name='lookup')
    async def lookup() -> str:
        return 'shelf 3'

    class SwitchToBackup(Middleware):
        async def wrap_model(
            self,
            params: ModelHookParams,
            ctx: MiddlewareContext,
            next_fn: Callable[[ModelHookParams, MiddlewareContext], Awaitable[ModelResponse]],
        ) -> ModelResponse:
            try:
                return await next_fn(params, ctx)
            except GenkitError:
                model = await ctx.ai.lookup_model('backup')
                assert model is not None
                return (await model.run(params.request, context=ctx.context)).response

    response = await ai.generate(prompt='is the oat milk in stock?', tools=['lookup'], use=[SwitchToBackup()])

    assert response.text == 'in stock'
    assert response.usage is not None
    assert response.usage.input_tokens == 100
    assert response.total_usage is not None
    assert response.total_usage.input_tokens == 110


@pytest.mark.asyncio
async def test_total_usage_counts_a_nested_generate_inside_a_tool() -> None:
    """A tool's own generate call reports its own total and adds to the outer one."""
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    summarizer, _ = define_scripted_model(ai, 'summarizer')
    summarizer.responses = [_answers('two specials', usage=GenerationUsage(input_tokens=100))]
    inner_totals: list[GenerationUsage | None] = []

    @ai.tool(name='lookup')
    async def lookup() -> str:
        inner = await ai.generate(model='summarizer', prompt='summarize the specials board')
        inner_totals.append(inner.total_usage)
        return inner.text

    pm.responses = [
        _calls_tool(ref='1', usage=GenerationUsage(input_tokens=1)),
        _answers('There are two specials.', usage=GenerationUsage(input_tokens=2)),
    ]

    response = await ai.generate(prompt='any specials?', tools=['lookup'])

    assert inner_totals == [GenerationUsage(input_tokens=100)]
    assert response.total_usage == GenerationUsage(input_tokens=103)
