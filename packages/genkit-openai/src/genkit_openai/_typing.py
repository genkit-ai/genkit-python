# Copyright 2025 Google LLC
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

"""OpenAI configuration for Genkit.

This module defines configuration schemas that align with the OpenAI Chat
Completions API.

See Also:
    - OpenAI API Reference: https://platform.openai.com/docs/api-reference/chat/create
    - OpenAI Python SDK: https://github.com/openai/openai-python
    - Text Generation Guide: https://platform.openai.com/docs/guides/text-generation
    - Reasoning Models Guide: https://platform.openai.com/docs/guides/reasoning
    - Structured Outputs Guide: https://platform.openai.com/docs/guides/structured-outputs
    - Function Calling Guide: https://platform.openai.com/docs/guides/function-calling
    - Audio Guide: https://platform.openai.com/docs/guides/audio
    - Prompt Caching Guide: https://platform.openai.com/docs/guides/prompt-caching
"""

from typing import Any, Literal

from pydantic import Field, field_validator

from genkit.model import ModelConfig
from genkit.plugin_api import StrEnum


class ReasoningEffort(StrEnum):
    """Reasoning effort level for reasoning models (o-series, GPT-5 and GPT-6).

    Controls how much effort the model spends on reasoning before responding.
    Higher values produce more thorough reasoning but use more tokens. Each
    model accepts only some of these values.

    See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-reasoning_effort
    """

    NONE = 'none'
    MINIMAL = 'minimal'
    LOW = 'low'
    MEDIUM = 'medium'
    HIGH = 'high'
    XHIGH = 'xhigh'
    # Mistral's Chat Completions and some OpenAI models on the Responses API
    # take it. A Chat Completions request to any other target refuses it
    # before the request.
    MAX = 'max'


class Verbosity(StrEnum):
    """Verbosity level for model responses.

    Controls how verbose the model's response will be.
    Lower values produce more concise responses.

    See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-verbosity
    """

    LOW = 'low'
    MEDIUM = 'medium'
    HIGH = 'high'


class ServiceTier(StrEnum):
    """Service tier for request processing.

    Controls the processing type used for serving the request.

    See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-service_tier
    """

    AUTO = 'auto'
    DEFAULT = 'default'
    FLEX = 'flex'
    SCALE = 'scale'
    PRIORITY = 'priority'


class PromptCacheRetention(StrEnum):
    """Prompt cache retention policy.

    Controls how long cached prefixes are kept active.

    See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-prompt_cache_retention
    """

    IN_MEMORY = 'in-memory'
    HOURS_24 = '24h'


class WebSearchContextSize(StrEnum):
    """Web search context size.

    Controls the amount of context window space to use for search results.

    See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-web_search_options
    """

    LOW = 'low'
    MEDIUM = 'medium'
    HIGH = 'high'


# Tool types whose calls come back for the app to run; Genkit answers only function calls, as Genkit tools.
_APP_RUN_TOOL_TYPES = frozenset({
    'function',
    'custom',
    'computer',
    'computer_use_preview',
    'local_shell',
    'shell',
    'apply_patch',
})


class OpenAIConfig(ModelConfig):
    """OpenAI configuration for Genkit.

    This schema provides full control over OpenAI Chat Completions and
    Responses API parameters. ``transport`` picks the API; the fields marked
    "Responses only" raise on Chat Completions. On Responses,
    ``stop_sequences`` (unless empty), ``response_format``, ``n`` (unless 1),
    ``seed``, ``modalities`` (unless ``['text']``), ``audio`` and
    ``web_search_options`` raise, and the other fields only Chat Completions
    reads are not sent.

    Official Documentation:
        - API Reference: https://platform.openai.com/docs/api-reference/chat/create
        - Python SDK Types: https://github.com/openai/openai-python/blob/main/src/openai/types/chat/completion_create_params.py

    Attributes:
        model: Model ID override (e.g., 'gpt-5.5', 'gpt-6-luna').
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-model

        temperature: Sampling temperature (0.0 to 2.0). Higher = more random.
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-temperature

        top_p: Nucleus sampling probability (0.0 to 1.0).
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-top_p

        stream: Whether to stream the response.
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-stream

        n: Number of completions to generate.
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-n

        frequency_penalty: Penalize tokens by frequency (-2.0 to 2.0).
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-frequency_penalty

        presence_penalty: Penalize tokens by presence (-2.0 to 2.0).
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-presence_penalty

        logit_bias: Modify likelihood of specific tokens (-100 to 100).
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-logit_bias

        logprobs: Whether to return log probabilities.
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-logprobs

        top_logprobs: Number of top log probabilities to return (0-20).
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-top_logprobs

        seed: Random seed for deterministic sampling (beta). Sent as
            ``random_seed`` to Mistral (see ``_models/_mistral.py``).
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-seed

        safety_identifier: Stable identifier for detecting policy violations.
            OpenAI's ``user`` field is not declared; send it with
            ``extra={'user': ...}`` for a server that reads it.
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-safety_identifier

        prompt_cache_key: Identifier for caching optimization.
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-prompt_cache_key

        prompt_cache_retention: Cache retention policy ('in-memory' or '24h').
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-prompt_cache_retention

        reasoning_effort: Reasoning effort for reasoning models (o-series, GPT-5, GPT-6).
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-reasoning_effort

        verbosity: Response verbosity level (low, medium, high).
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-verbosity

        parallel_tool_calls: Enable parallel function calling.
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-parallel_tool_calls

        response_format: Output format (text, json_object, json_schema).
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-response_format

        modalities: Output modalities (['text'] or ['text', 'audio']).
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-modalities

        audio: Audio output parameters.
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-audio

        service_tier: Processing tier (auto, default, flex, priority).
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-service_tier

        store: Store completion for distillation/evals. On Responses, unset
            sends ``false`` (history is replayed from the messages), or
            ``true`` with ``previous_response_id``. ``true`` also chains on
            the newest model message from a stored response in the history
            and sends only the leading system messages and the messages
            after it.
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-store

        metadata: Key-value pairs for the object (up to 16).
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-metadata

        prediction: Predicted output content for regeneration.
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-prediction

        stream_options: Streaming options (e.g., include_usage). Not sent
            to Mistral, which has no such field (see ``_models/_mistral.py``).
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-stream_options

        web_search_options: Web search tool configuration.
            See: https://platform.openai.com/docs/api-reference/chat/create#chat-create-web_search_options

        max_output_tokens: Genkit's cross-model reply cap (``maxOutputTokens``
            in the Dev UI). Sent as ``max_tokens``, or ``max_completion_tokens``
            on reasoning models and when ``reasoning_effort`` is set. Always
            ``max_tokens`` to Mistral (see ``_models/_mistral.py``).

        stop_sequences: Genkit's cross-model stop strings. Sent as ``stop``.

        transport: The OpenAI API that serves the request: ``'chat_completions'``
            or ``'responses'``. Unset: the ``OpenAI(transport=...)`` option, else
            ``'responses'`` for models OpenAI serves only there, else
            ``'chat_completions'``. Only ``OpenAI()`` serves ``'responses'``.

        previous_response_id: Responses only. Continue a stored response. When
            a model message in the history has this ``responseId``, or comes
            from a stored response chained on this id (its
            ``previousResponseId``), the request chains on the newest model
            message from a stored response from there on, else on that message,
            so a tool loop chains on: only the leading system messages and the
            messages after the one it chains on are sent. Otherwise this id is
            used and all messages are sent.
            See: https://platform.openai.com/docs/api-reference/responses/create#responses-create-previous_response_id

        reasoning_summary: Responses only. Ask for reasoning summaries
            ('auto', 'concise', 'detailed'), returned as reasoning parts.
            See: https://platform.openai.com/docs/api-reference/responses/create#responses-create-reasoning

        strict: Responses only. Whether the output schema is enforced
            strictly (``text.format.strict``). Defaults to true. ``True``
            without a JSON output schema raises.

        tools: Responses only. OpenAI built-in tools as raw tool objects, such
            as ``[{'type': 'web_search'}]``, sent after the Genkit tools.
            A tool the app runs (``function``, ``custom``, ``computer``,
            ``shell``, ``apply_patch``, ...) raises: pass it to
            ``generate(tools=...)`` as a Genkit tool. An ``mcp`` tool raises
            unless its ``require_approval`` is ``'never'``.
            See: https://platform.openai.com/docs/guides/tools

        extra: Request body fields this class doesn't declare, such as a
            field a newer API version or an OpenAI-compatible server added.
            A field Genkit builds from the request (``model``, ``stream``,
            ``tools`` and the like) or a client setting such as ``timeout``
            raises.

            On Chat Completions it is sent as the OpenAI SDK's
            ``extra_body``, which replaces a top-level field of the same
            name, so ``extra={'temperature': 0.9}`` wins over
            ``temperature`` (and ``extra={'max_tokens': 256}`` or
            ``extra={'max_completion_tokens': 256}`` overrides the
            reply-cap field). Nothing else inside it is checked.

            On Responses, ``reasoning`` and ``text`` merge with what the
            declared fields set, and a declared field wins on a shared key
            (``reasoning_effort`` over ``reasoning.effort``);
            ``text.format`` raises, since Genkit builds it from the output
            format. ``instructions`` is appended to the system
            instructions, and ``include`` adds to the list Genkit sends.
            ``instructions`` must be a string, ``reasoning`` and ``text``
            objects, and ``include`` a list, or the request raises
            ``INVALID_ARGUMENT``; ``None`` counts as unset. Any other
            top-level key replaces the field of the same name.

    Any undeclared top-level key (including ``max_tokens``,
    ``max_completion_tokens``, and ``stop``) raises, so a typo like
    ``temprature`` fails by name instead of reaching OpenAI.
    """

    # Dev UI and reflection send camelCase. frequencyPenalty binds and goes
    # out as frequency_penalty; maxOutputTokens goes out as the token cap.
    # Both spellings and extra='forbid' come from GenkitConfig; a create()
    # param this class doesn't declare goes in ``extra`` and is sent as
    # ``extra_body``.

    # Core generation parameters
    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-model
    model: str | None = None

    # temperature and top_p come from ModelConfig; OpenAI's ranges are
    # applied without re-declaring them.
    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-temperature
    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-top_p
    common_field_bounds = {'temperature': (0.0, 2.0), 'top_p': (0.0, 1.0)}

    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-stream
    stream: bool | None = None

    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-n
    n: int | None = Field(default=None, ge=1)

    # Penalty parameters
    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-frequency_penalty
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)

    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-presence_penalty
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)

    # Token probability parameters
    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-logit_bias
    logit_bias: dict[str, int] | None = None

    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-logprobs
    logprobs: bool | None = None

    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-top_logprobs
    top_logprobs: int | None = Field(default=None, ge=0, le=20)

    # Determinism (beta feature)
    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-seed
    seed: int | None = None

    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-safety_identifier
    safety_identifier: str | None = None

    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-prompt_cache_key
    prompt_cache_key: str | None = None

    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-prompt_cache_retention
    prompt_cache_retention: PromptCacheRetention | None = None

    # Reasoning models (o-series, GPT-5, GPT-6)
    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-reasoning_effort
    # https://platform.openai.com/docs/guides/reasoning
    reasoning_effort: ReasoningEffort | None = None

    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-verbosity
    verbosity: Verbosity | None = None

    # Tool calling
    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-parallel_tool_calls
    # https://platform.openai.com/docs/guides/function-calling#configuring-parallel-function-calling
    parallel_tool_calls: bool | None = None

    # Output format control
    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-response_format
    # https://platform.openai.com/docs/guides/structured-outputs
    response_format: dict[str, Any] | None = None

    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-modalities
    modalities: list[Literal['text', 'audio']] | None = None

    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-audio
    # https://platform.openai.com/docs/guides/audio
    audio: dict[str, Any] | None = None

    # Service configuration
    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-service_tier
    # https://platform.openai.com/docs/guides/flex-processing
    service_tier: ServiceTier | None = None

    # Storage and metadata
    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-store
    # https://platform.openai.com/docs/guides/distillation
    store: bool | None = None

    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-metadata
    metadata: dict[str, str] | None = None

    # Optimization
    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-prediction
    # https://platform.openai.com/docs/guides/predicted-outputs
    prediction: dict[str, Any] | None = None

    # Streaming options
    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-stream_options
    stream_options: dict[str, Any] | None = None

    # Web search
    # https://platform.openai.com/docs/api-reference/chat/create#chat-create-web_search_options
    # https://platform.openai.com/docs/guides/tools-web-search
    web_search_options: dict[str, Any] | None = None

    transport: Literal['chat_completions', 'responses'] | None = None

    # https://platform.openai.com/docs/api-reference/responses/create
    previous_response_id: str | None = None

    reasoning_summary: Literal['auto', 'concise', 'detailed'] | None = None

    strict: bool | None = None

    tools: list[dict[str, Any]] | None = None

    @field_validator('previous_response_id', 'reasoning_summary', mode='before')
    @classmethod
    def _empty_string_is_unset(cls, value: object) -> object:
        return None if value == '' else value

    @field_validator('tools', mode='before')
    @classmethod
    def _empty_tools_is_unset(cls, value: object) -> object:
        return None if value == [] else value

    @field_validator('tools')
    @classmethod
    def _check_builtin_tools(cls, tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        for tool in tools or []:
            tool_type = tool.get('type')
            if not isinstance(tool_type, str):
                raise ValueError("each config tools entry needs a string 'type', such as {'type': 'web_search'}")
            if tool_type in _APP_RUN_TOOL_TYPES:
                raise ValueError(
                    f'config tools takes tools OpenAI runs, not {tool_type!r}; '
                    'pass tools your app runs as Genkit tools (generate(tools=[...]))'
                )
            if tool_type == 'mcp' and tool.get('require_approval') != 'never':
                raise ValueError(
                    'config tools takes an mcp tool only with require_approval: "never"; '
                    'the plugin cannot answer an mcp_approval_request'
                )
        return tools
