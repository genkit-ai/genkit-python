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

"""Which OpenAI models need which API. Data only; ``_transport.py`` reads it."""

from typing import Final

# Served by OpenAI only on /v1/responses. A suffixed id (gpt-5.5-pro-2026-04-23) counts as its base.
RESPONSES_ONLY_MODELS: Final = (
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

# Responses models that reject stream=True. A suffixed id counts as its base.
NON_STREAMING_RESPONSES_MODELS: Final = ('o1-pro', 'o3-pro')

# Models that take function tools on /v1/responses but not on /v1/chat/completions. A suffixed id counts as its base.
CHAT_COMPLETIONS_NO_TOOLS_MODELS: Final = (
    'gpt-6-astra',
    'gpt-6.1-sol',
    'gpt-6-astra-healthcare',
    'gpt-6.1-sol-healthcare',
)
