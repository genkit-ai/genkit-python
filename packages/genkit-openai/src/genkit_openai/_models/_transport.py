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

"""Which OpenAI API serves a request, and the checks each API needs."""

from typing import Any, Literal, TypeAlias, cast

from genkit_openai._models._model_info import REASONING_MODELS
from genkit_openai._models._transport_data import (
    CHAT_COMPLETIONS_NO_TOOLS_MODELS,
    NON_STREAMING_RESPONSES_MODELS,
    RESPONSES_ONLY_MODELS,
)
from genkit_openai._models._utils import _base_id, _undated
from genkit_openai._typing import OpenAIConfig

from genkit import GenkitError
from genkit.model import ModelRequest, ModelSupports
from genkit.plugin_api import Action

Transport: TypeAlias = Literal['chat_completions', 'responses']
TRANSPORTS: tuple[Transport, ...] = ('chat_completions', 'responses')

# OpenAIConfig fields that only the Responses API reads, by field name.
RESPONSES_ONLY_FIELDS = ('previous_response_id', 'reasoning_summary', 'strict', 'tools')
# The same fields plus transport, as the Dev UI form names them.
_RESPONSES_OPTION_ALIASES = ('transport', 'previousResponseId', 'reasoningSummary', 'strict', 'tools')


def _matches(model: str, bases: tuple[str, ...]) -> bool:
    model = _base_id(model)
    return any(model == base or model.startswith(f'{base}-') for base in bases)


def is_responses_only(model: str) -> bool:
    """Whether OpenAI serves ``model`` only on the Responses API (``gpt-5.5-pro``, ``gpt-5.5-pro-2026-04-23``)."""
    return _matches(model, RESPONSES_ONLY_MODELS)


def is_non_streaming(model: str) -> bool:
    """Whether the Responses API rejects ``stream=True`` for ``model``."""
    return _matches(model, NON_STREAMING_RESPONSES_MODELS)


def is_reasoning_model(model: str) -> bool:
    """Whether ``model`` is Responses-only, or a catalogued reasoning model or a dated snapshot of one.

    Any other id is not, even a reasoning model the catalog does not list yet.
    """
    return is_responses_only(model) or _undated(_base_id(model)) in REASONING_MODELS


def resolve_transport(
    *, requested: Transport | None, plugin_default: Transport | None, model: str, on_openai: bool
) -> Transport:
    """The API a request goes to: the request's value, the plugin's, then the model's default.

    The model default is ``'responses'`` for a Responses-only model on OpenAI's
    own host. Behind any other base URL it is ``'chat_completions'``, since a
    gateway may serve the same id there.
    """
    if requested is not None:
        return requested
    if plugin_default is not None:
        return plugin_default
    return 'responses' if on_openai and is_responses_only(model) else 'chat_completions'


def check_chat_completions_config(config: OpenAIConfig, *, offers_responses: bool) -> None:
    """Raise INVALID_ARGUMENT when a Chat Completions request carries a Responses-only setting.

    ``offers_responses`` says whether the plugin can send the request over the
    Responses API instead; only then does the error point at ``transport='responses'``.
    """
    if config.transport == 'responses':
        raise GenkitError(
            status='INVALID_ARGUMENT',
            message="transport='responses' is served only by OpenAI(); this model uses Chat Completions",
        )
    set_fields = [name for name in RESPONSES_ONLY_FIELDS if getattr(config, name) is not None]
    if set_fields:
        names = ', '.join(cast(str, OpenAIConfig.model_fields[name].alias) for name in set_fields)
        needs = "transport='responses'" if offers_responses else 'the Responses API, which only OpenAI() serves'
        raise GenkitError(
            status='INVALID_ARGUMENT',
            message=f'{names} needs {needs}; this request uses Chat Completions',
        )


def check_chat_completions_tools(
    *, model: str, request: ModelRequest, on_openai: bool, supports: ModelSupports | None
) -> None:
    """Raise INVALID_ARGUMENT for function tools that OpenAI's Chat Completions refuses for ``model``.

    That is a model that takes them only on the Responses API, or one whose catalog
    ``supports`` has ``tools=False``. Behind another host the request goes out unchanged,
    since a gateway may serve tools for the same id.
    """
    if not (on_openai and request.tools):
        return
    if _matches(model, CHAT_COMPLETIONS_NO_TOOLS_MODELS):
        raise GenkitError(
            status='INVALID_ARGUMENT',
            message=(
                f'{model} takes function tools only on the Responses API, not on Chat Completions. '
                f"Set config transport='responses' or use OpenAI.responses_model({model!r})."
            ),
        )
    if supports is not None and supports.tools is False:
        raise GenkitError(status='INVALID_ARGUMENT', message=f'{model} does not support tools')


def drop_responses_options(action: Action) -> None:
    """Take the Responses-only fields out of a chat-only action's published config schema."""
    options = cast(dict[str, Any], action.metadata['model'])['customOptions']
    properties = cast(dict[str, Any], options['properties'])
    for alias in _RESPONSES_OPTION_ALIASES:
        properties.pop(alias, None)
