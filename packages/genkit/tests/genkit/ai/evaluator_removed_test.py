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

"""Tests for the removed genkit.evaluator upgrade-guidance stub."""

from __future__ import annotations

import importlib

import pytest


def test_importing_genkit_evaluator_raises_module_not_found_with_guidance() -> None:
    """genkit-google-genai 0.14 skips evaluators only on ModuleNotFoundError(name='genkit.evaluator')."""
    with pytest.raises(ModuleNotFoundError) as exc_info:
        importlib.import_module('genkit.evaluator')

    err = exc_info.value
    assert err.name == 'genkit.evaluator'
    msg = str(err)
    assert 'genkit-evaluators' in msg
    assert 'genkit-google-genai' in msg
