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

"""The curated transport data: which models need the Responses API."""

from typing import cast

import pytest
from genkit_openai._models._model_info import REASONING_MODELS, SUPPORTED_OPENAI_MODELS, KnownGpt
from genkit_openai._models._transport import is_non_streaming, is_reasoning_model, is_responses_only
from genkit_openai._models._transport_data import (
    CHAT_COMPLETIONS_NO_TOOLS_MODELS,
    NON_STREAMING_RESPONSES_MODELS,
    RESPONSES_ONLY_MODELS,
)


def test_curated_lists_are_the_shared_cross_sdk_data() -> None:
    """The lists hold exactly the ids every Genkit SDK routes the same way."""
    assert RESPONSES_ONLY_MODELS == (
        'gpt-5-pro',
        'gpt-5.2-pro',
        'gpt-5.4-pro',
        'gpt-5.5-pro',
        'gpt-5-codex',
        'gpt-5.1-codex',
        'gpt-5.1-codex-mini',
        'gpt-5.1-codex-max',
        'gpt-5.2-codex',
        'gpt-5.3-codex',
        'codex-mini-latest',
        'o1-pro',
        'o3-pro',
        'gpt-5.6-cyber',
    )
    assert NON_STREAMING_RESPONSES_MODELS == ('o1-pro', 'o3-pro')
    assert CHAT_COMPLETIONS_NO_TOOLS_MODELS == (
        'gpt-6-astra',
        'gpt-6.1-sol',
        'gpt-6-astra-healthcare',
        'gpt-6.1-sol-healthcare',
    )


def test_curated_lists_are_consistent() -> None:
    """No duplicates, non-streaming ids are Responses-only, and no-tools ids serve both APIs."""
    assert len(set(RESPONSES_ONLY_MODELS)) == len(RESPONSES_ONLY_MODELS)
    assert set(NON_STREAMING_RESPONSES_MODELS) <= set(RESPONSES_ONLY_MODELS)
    assert not set(CHAT_COMPLETIONS_NO_TOOLS_MODELS) & set(RESPONSES_ONLY_MODELS)


def test_catalog_agrees_with_curated_lists() -> None:
    """Catalog ids that route to Responses are curated, and no-tools catalog ids advertise the Responses tools."""
    for name in SUPPORTED_OPENAI_MODELS:
        if is_responses_only(name):
            assert name in RESPONSES_ONLY_MODELS
    for name in set(CHAT_COMPLETIONS_NO_TOOLS_MODELS) & set(SUPPORTED_OPENAI_MODELS):
        supports = SUPPORTED_OPENAI_MODELS[cast(KnownGpt, name)].supports
        assert supports is not None
        assert supports.tools is True


@pytest.mark.parametrize('model', [*RESPONSES_ONLY_MODELS, 'o3-pro-2025-06-10', 'gpt-5-pro-preview'])
def test_curated_ids_and_suffixed_forms_are_responses_only(model: str) -> None:
    """Each curated id and a suffixed form of one route like their base."""
    assert is_responses_only(model)


@pytest.mark.parametrize('model', ['gpt-5', 'gpt-5.1', 'o3', 'gpt-5-nano', 'gpt-5-professional', 'gpt-6-astra', ''])
def test_other_ids_are_not_responses_only(model: str) -> None:
    """A shared prefix without the dash boundary does not match."""
    assert not is_responses_only(model)


def test_non_streaming_matches_suffixed_ids() -> None:
    """o3-pro snapshots don't stream; gpt-5-pro does."""
    assert is_non_streaming('o3-pro-2025-06-10')
    assert not is_non_streaming('gpt-5-pro')


def test_reasoning_models_are_catalogued() -> None:
    """Every reasoning id is a catalog id, and every catalog id but the listed ones is a reasoning id."""
    assert set(SUPPORTED_OPENAI_MODELS) >= REASONING_MODELS
    assert set(SUPPORTED_OPENAI_MODELS) - REASONING_MODELS == {
        'chat-latest',
        'gpt-4o',
        'gpt-4o-mini',
        'gpt-4.1',
        'gpt-4.1-mini',
        'gpt-5-search-api',
    }


@pytest.mark.parametrize(
    'model',
    [
        'gpt-5.5',
        'o3',
        'gpt-6-astra',
        'gpt-6.1-sol',
        'gpt-5.4-nano-2026-03-17',
        'o3-pro',
        'o3-pro-2025-06-10',
        'ft:gpt-5.4-mini-2026-03-17:org::abc',
    ],
)
def test_reasoning_ids_and_their_snapshots_are_reasoning_models(model: str) -> None:
    """A reasoning id, its dated snapshot, a fine-tune of one, and any Responses-only id are reasoning models."""
    assert is_reasoning_model(model)


@pytest.mark.parametrize(
    'model',
    [
        'gpt-4o',
        'gpt-4.1-mini-2025-04-14',
        'ft:gpt-4.1-mini-2025-04-14:org::abc',
        'chat-latest',
        'gpt-5-search-api',
        'gpt-5.5-preview',
        'my-model-1',
        '',
    ],
)
def test_other_ids_are_not_reasoning_models(model: str) -> None:
    """Other catalog ids, other suffixes, and ids the catalog does not know are not reasoning models."""
    assert not is_reasoning_model(model)
