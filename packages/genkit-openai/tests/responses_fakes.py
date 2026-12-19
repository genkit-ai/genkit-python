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

"""A fake OpenAI server for Responses API tests, and builders for its replies."""

import json
from typing import Any

import httpx
from genkit_openai import OpenAI

from genkit import Genkit

Item = dict[str, Any]


def response(
    output: list[Item],
    *,
    status: str = 'completed',
    response_id: str = 'resp_1',
    usage: dict[str, Any] | None = None,
    **extra: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """A /v1/responses reply body."""
    return {
        'id': response_id,
        'object': 'response',
        'created_at': 0,
        'model': 'gpt-5-nano',
        'status': status,
        'output': output,
        'error': None,
        'incomplete_details': None,
        'parallel_tool_calls': True,
        'tool_choice': 'auto',
        'tools': [],
        'usage': usage or {'input_tokens': 3, 'output_tokens': 2, 'total_tokens': 5},
        **extra,
    }


def message(*texts: str, item_id: str = 'msg_1', **extra: Any) -> Item:  # noqa: ANN401
    """A message output item with one ``output_text`` entry per text."""
    return {
        'id': item_id,
        'type': 'message',
        'status': 'completed',
        'role': 'assistant',
        'content': [{'type': 'output_text', 'text': t, 'annotations': [], 'logprobs': []} for t in texts],
        **extra,
    }


def reasoning(*summaries: str, item_id: str = 'rs_1', encrypted: str | None = 'enc-test') -> Item:
    """A reasoning output item."""
    item: Item = {
        'id': item_id,
        'type': 'reasoning',
        'summary': [{'type': 'summary_text', 'text': s} for s in summaries],
    }
    if encrypted is not None:
        item['encrypted_content'] = encrypted
    return item


def function_call(name: str, arguments: object, *, call_id: str = 'call_1', item_id: str = 'fc_1') -> Item:
    """A function_call output item."""
    return {
        'id': item_id,
        'type': 'function_call',
        'status': 'completed',
        'call_id': call_id,
        'name': name,
        'arguments': json.dumps(arguments),
    }


_CHAT_REPLY = {
    'id': 'chatcmpl-1',
    'object': 'chat.completion',
    'created': 0,
    'model': 'gpt-5.5',
    'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'chat answer'}}],
    'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
}


def sse(events: list[dict[str, Any]]) -> str:
    """Server-sent events for ``events``, as the Responses API streams them."""
    return ''.join(
        f'event: {e["type"]}\ndata: {json.dumps({"sequence_number": i, **e})}\n\n' for i, e in enumerate(events)
    )


class ResponsesServer:
    """Plays scripted /v1/responses replies in order and records every request.

    A reply is a dict (JSON body), a str (an SSE stream) or an ``httpx.Response``
    sent as it is, such as an error status. /v1/chat/completions always answers
    ``'chat answer'``.
    """

    def __init__(self, *replies: dict[str, Any] | str | httpx.Response) -> None:
        """Script the /v1/responses replies."""
        self.replies = list(replies)
        self.requests: list[tuple[str, dict[str, Any]]] = []

    @property
    def bodies(self) -> list[dict[str, Any]]:
        """The /v1/responses request bodies, in order."""
        return [body for path, body in self.requests if path.endswith('/responses')]

    @property
    def paths(self) -> list[str]:
        """The request paths, in order."""
        return [path for path, _ in self.requests]

    def handler(self, request: httpx.Request) -> httpx.Response:
        """Answer one request."""
        body = json.loads(request.content)
        self.requests.append((request.url.path, body))
        if request.url.path.endswith('/chat/completions'):
            return httpx.Response(200, json=_CHAT_REPLY)
        reply = self.replies.pop(0) if self.replies else response([message('ok')])
        if isinstance(reply, httpx.Response):
            return reply
        if isinstance(reply, str):
            return httpx.Response(200, text=reply, headers={'content-type': 'text/event-stream'})
        return httpx.Response(200, json=reply)

    def genkit(self, **plugin_options: Any) -> Genkit:  # noqa: ANN401
        """A Genkit app whose OpenAI plugin talks to this server."""
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        client_options = {'http_client': http_client, 'max_retries': 0}
        return Genkit(plugins=[OpenAI(api_key='test-key', client_options=client_options, **plugin_options)])
