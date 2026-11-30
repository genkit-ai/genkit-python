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

"""Genkit: generation, tools, structured output, flows and agents for Python.

Register plugins, define flows and tools, and run generation.

Example:
    from genkit import Genkit
    from genkit_google_genai import GoogleAI

    ai = Genkit(plugins=[GoogleAI()], model=GoogleAI.gemini('gemini-flash-latest'))

    @ai.flow
    async def suggest_dish(cuisine: str) -> str:
        res = await ai.generate(prompt=f'Suggest one {cuisine} dish.')
        return res.text

    async def main() -> None:
        print(await suggest_dish('Thai'))
        # => Green curry with chicken

    if __name__ == '__main__':
        ai.run_main(main())
"""

from genkit._ai._aio import Genkit
from genkit._ai._prompt import (
    ModelStreamResponse,
    Prompt,
)
from genkit._core._action import FlowContext, StreamResponse
from genkit._core._error import ErrorReason, Failure, GenkitError, Interrupt, PublicError
from genkit._core._flow import Flow
from genkit._core._google_cloud import GoogleCloud
from genkit._core._logger import GenkitLogger, get_logger
from genkit._core._model import (
    Document,
    Message,
    ModelResponse,
    ModelResponseChunk,
    MultipartToolResponse,
    Part,
    ToolChoice,
)
from genkit._core._operation import Operation
from genkit._core._tool import Tool, ToolContext
from genkit._core._typing import Embedding, FinishReason, Media, Role

__all__ = [
    'Genkit',
    'GoogleCloud',
    # Construct a turn
    'Message',
    'Role',
    'Part',
    'Media',
    'Document',
    'ToolChoice',
    # What came back
    'ModelResponse',
    'ModelResponseChunk',
    'Failure',
    'ModelStreamResponse',
    'StreamResponse',
    'FinishReason',
    # Embed, evaluate, and background jobs
    'Embedding',
    'Operation',
    # Tools and HITL
    'Tool',
    'ToolContext',
    'Interrupt',
    'MultipartToolResponse',
    # Flows, prompts, errors
    'Flow',
    'FlowContext',
    'Prompt',
    'GenkitError',
    'PublicError',
    'ErrorReason',
    # Log lines that reach the Dev UI trace panel
    'GenkitLogger',
    'get_logger',
]
