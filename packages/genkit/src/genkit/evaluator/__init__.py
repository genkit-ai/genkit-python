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

"""Removed in genkit 0.15.0; raises ModuleNotFoundError with upgrade instructions."""

raise ModuleNotFoundError(
    'genkit.evaluator was removed in genkit 0.15.0. An installed package still imports it:\n'
    '  - genkit-evaluators: uninstall it, or stay on genkit 0.14\n'
    '  - genkit-google-genai older than 0.14: run `pip install -U genkit-google-genai`',
    name='genkit.evaluator',
)
