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

"""Any server that speaks the OpenAI API, registered under a name you pick."""

from collections.abc import Mapping
from typing import Any, Protocol, overload

from openai import APIError, AsyncOpenAI

from genkit import GenkitError, ModelResponse, get_logger
from genkit.embedder import EmbedContext, Embedder, EmbedderInfo, EmbedderSupports, EmbedRequest, EmbedResponse
from genkit.model import Model, ModelContext, ModelInfo, ModelRef, ModelRequest, ModelSupports
from genkit.plugin_api import Action, ActionKind, Plugin, loop_local_client
from genkit_openai._google_cloud import MODEL_GARDEN_NAME, GoogleCloud, GoogleCloudServer
from genkit_openai._models._handler import OpenAIModelHandler
from genkit_openai._models._mistral import is_mistral
from genkit_openai._models._model import OpenAIModel
from genkit_openai._models._transport import drop_responses_options
from genkit_openai._openai_plugin import (
    ApiKey,
    _build_compatible_client,
    _client_kwargs,
    _split_tenant_headers,
    _with_tenant_key,
    embed_texts,
)
from genkit_openai._secrets import context_api_key
from genkit_openai._typing import OpenAIConfig

logger = get_logger(__name__)

# Sent when the server needs no key. AsyncOpenAI requires one, and without a
# value it would read OPENAI_API_KEY and send an OpenAI key to another server.
_NO_KEY = 'no-key'

# Generic OpenAI-compatible chat capabilities. Constrained JSON schema stays
# unset so Genkit keeps schema instructions in the prompt for servers that only
# support prompt-guided or schema-less JSON mode.
_COMPATIBLE_SUPPORTS = ModelSupports(
    multiturn=True,
    media=True,
    tools=True,
    tool_choice=True,
    system_role=True,
    output=['json', 'text'],
)


def _validate_name(name: object) -> str:
    """Validate that a plugin namespace is a single segment without ``/``, ``:``, whitespace, or control chars."""
    if (
        not isinstance(name, str)
        or not name
        or '/' in name
        or ':' in name
        or any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name)
    ):
        raise ValueError(
            "OpenAICompatible name must be a non-empty string without '/', ':', whitespace, or control characters, "
            f'got {name!r}'
        )
    return name


class _Server(Protocol):
    """Where an OpenAICompatible plugin sends its calls, and how they're authenticated."""

    async def request_client(self, api_key: str | None) -> AsyncOpenAI:
        """The client for one call, given the caller's ``context.secrets`` key, if any."""
        ...

    async def model_ids(self) -> list[str]:
        """Ids for the Dev UI list.

        Raises:
            APIError: The server rejected the listing.
        """
        ...


class _BaseUrlServer:
    """A server named by ``base_url``, with a static key, a token function, or no key."""

    def __init__(self, options: dict[str, Any]) -> None:
        self._options = options
        self._tenant_headers, self._pins_authorization = _split_tenant_headers(options.get('default_headers'))

    @loop_local_client
    def _client(self) -> AsyncOpenAI:
        return _build_compatible_client(self._options)

    async def request_client(self, api_key: str | None) -> AsyncOpenAI:
        """The plugin's client, or a copy on the caller's key."""
        client = self._client()
        if not api_key:
            return client
        return _with_tenant_key(
            client,
            api_key,
            tenant_headers=self._tenant_headers,
            pins_authorization=self._pins_authorization,
            plugin='OpenAICompatible',
        )

    async def model_ids(self) -> list[str]:
        """What the server's ``/models`` lists."""
        page = await self._client().models.list()
        data = getattr(page, 'data', None)
        if not isinstance(data, list):
            raise TypeError(f'/models returned unexpected data: {type(page).__name__}')
        return [m.id for m in data if isinstance(getattr(m, 'id', None), str) and m.id]


class OpenAICompatible(Plugin):
    """Any OpenAI-compatible server (OpenRouter, Together, Groq, vLLM, LiteLLM) under a name you pick.

    Models and embedders register as ``<name>/<id>``, and ``<id>`` goes to the
    server exactly as written, so ids with slashes (``meta-llama/...``,
    ``openai/gpt-4o``) need no escaping. There's no built-in model list:
    any id resolves when you call it, and the Dev UI lists what the server's
    ``/models`` returns. Several instances, and an ``OpenAI()``, can run side
    by side because each has its own name.

    For Google Cloud Model Garden's OpenAI-compatible models (Llama, Mistral
    and others), pass ``backend=GoogleCloud(...)`` instead of ``base_url=`` and
    ``api_key=``. The backend handles the endpoint and application default
    credentials, registering under ``modelgarden/`` by default (or any
    ``name=`` you pass).

    Example:
        ```python
        from genkit import Genkit
        from genkit_openai import GoogleCloud, OpenAI, OpenAICompatible

        # 1. OpenAI's API, plus OpenRouter under its own name
        openrouter = OpenAICompatible(name='openrouter', base_url='https://openrouter.ai/api/v1', api_key=key)
        ai = Genkit(plugins=[OpenAI(), openrouter])

        # 2. The id is OpenRouter's own, sent as written
        res = await ai.generate(model=openrouter.model('meta-llama/llama-3.3-70b-instruct'), prompt='Name a bakery.')
        print(res.text)
        # => Rise & Shine Bakehouse

        # 3. A local server that needs no key
        local = OpenAICompatible(name='local', base_url='http://localhost:8000/v1')
        # => models resolve as local/<id>

        # 4. Or use the built-in Google Cloud backend for Model Garden
        garden = OpenAICompatible(backend=GoogleCloud(project='bistro-prod'))
        garden.model('meta/llama-3.3-70b-instruct-maas')
        # => ModelRef(name='modelgarden/meta/llama-3.3-70b-instruct-maas', ...)
        ```
    """

    @overload
    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key: ApiKey | None = None,
        client_options: Mapping[str, Any] | None = None,
        backend: None = None,
    ) -> None: ...
    @overload
    def __init__(
        self,
        *,
        backend: GoogleCloud,
        name: str | None = None,
        base_url: str | None = None,
        client_options: Mapping[str, Any] | None = None,
    ) -> None: ...
    def __init__(
        self,
        *,
        name: str | None = None,
        base_url: str | None = None,
        api_key: ApiKey | None = None,
        client_options: Mapping[str, Any] | None = None,
        backend: GoogleCloud | None = None,
    ) -> None:
        """Point the plugin at one OpenAI-compatible server, or at Model Garden.

        Args:
            name: The namespace for this server's models and embedders, e.g.
                ``'openrouter'`` gives ``openrouter/<id>``. Required without a
                backend. With ``backend=GoogleCloud(...)`` it defaults to
                ``'modelgarden'``; pass another name to use a different
                namespace (for example, to run two regions or projects side by
                side).
            base_url: The server's API base URL up to and including ``/v1``,
                e.g. ``https://openrouter.ai/api/v1``; the SDK appends
                ``/chat/completions``. Required without a backend. With
                ``backend=GoogleCloud(...)`` it overrides the Model Garden endpoint.
            api_key: The server's key, or an async function that returns one
                before each request (for a token that expires). ``None`` sends
                no real key, for local servers. ``OPENAI_API_KEY`` is never
                read. Not used with ``backend=GoogleCloud(...)``.
            client_options: Other ``AsyncOpenAI`` settings, such as
                ``timeout``, ``max_retries``, ``default_headers``, or
                ``http_client``.
            backend: ``GoogleCloud(project=..., location=...)`` serves Model
                Garden's OpenAI-compatible models with application default
                credentials. Needs the ``google-cloud`` extra.

        Raises:
            ValueError: ``name`` or ``base_url`` missing without a backend, a
                ``name`` that is empty or contains ``/``, ``:``, whitespace, or
                control characters, a blank ``base_url``, ``api_key`` with
                ``GoogleCloud``, or a pinned ``Authorization`` header with
                ``GoogleCloud``.
            TypeError: ``backend`` isn't a ``GoogleCloud``, ``api_key`` isn't a
                string, async callable, or ``None``, or a ``client_options``
                key ``AsyncOpenAI`` doesn't take.
            ImportError: ``backend=GoogleCloud(...)`` without the ``google-cloud`` extra.
        """
        if backend is None:
            resolved_name = _validate_name(name)
            if not isinstance(base_url, str) or not base_url.strip():
                raise ValueError("OpenAICompatible needs base_url, e.g. 'https://openrouter.ai/api/v1'")
            options = _client_kwargs(
                api_key=api_key, base_url=base_url, client_options=client_options, plugin='OpenAICompatible'
            )
            raw_key = options.get('api_key')
            if raw_key is None:
                options['api_key'] = _NO_KEY
            elif not isinstance(raw_key, str) and not callable(raw_key):
                raise TypeError(
                    'OpenAICompatible api_key must be a string, an async callable, or None, '
                    f'got {type(raw_key).__name__}'
                )
            self._server: _Server = _BaseUrlServer(options)
            self.name = resolved_name
        else:
            if not isinstance(backend, GoogleCloud):
                got = type(backend)
                hint = (
                    f'{got.__module__}.{got.__name__}; import GoogleCloud from genkit_openai'
                    if got.__name__ == 'GoogleCloud'
                    else got.__name__
                )
                raise TypeError(f'OpenAICompatible backend must be GoogleCloud(...) or None, got {hint}')
            resolved_name = _validate_name(MODEL_GARDEN_NAME if name is None else name)
            self._server = GoogleCloudServer(backend, api_key=api_key, base_url=base_url, client_options=client_options)
            self.name = resolved_name
        self._list_actions_cache: list[Action] | None = None

    def model(self, name: str, *, config: OpenAIConfig | None = None) -> ModelRef[OpenAIConfig]:
        """Typed ref for one of this server's chat models, e.g. ``openrouter.model('openai/gpt-4o')``.

        Unlike ``OpenAI.gpt()``, this never strips ``<name>/`` from ``name``:
        providers such as OpenRouter have model ids that begin with their own
        name (e.g. ``openrouter/auto``).

        Args:
            name: The id the server knows the model by, sent as written.
            config: Default config for calls through this ref.
        """
        if not isinstance(name, str) or not name.strip():
            raise GenkitError(
                status='INVALID_ARGUMENT', message=f'{self.name}.model: model name must be a non-empty string.'
            )
        return ModelRef(name=f'{self.name}/{name}', config_schema=OpenAIConfig, config=config)

    async def _client_for(self, context: Mapping[str, Any] | None) -> AsyncOpenAI:
        """The server's client for one call, given the caller's context."""
        return await self._server.request_client(context_api_key(context))

    async def init(self) -> list[Action]:
        """Nothing up front: every id resolves on demand."""
        return []

    async def resolve(self, action_type: ActionKind, name: str) -> Action | None:
        """Build the action for ``name``, by the kind the caller asked for.

        Args:
            action_type: ``MODEL`` for chat, ``EMBEDDER`` for embeddings.
            name: The server's id, without this plugin's prefix.
        """
        if action_type == ActionKind.MODEL:
            return self._model_action(name)
        if action_type == ActionKind.EMBEDDER:
            return self._embedder_action(name)
        return None

    def _model_action(self, model_id: str) -> Action:
        info = ModelInfo(label=f'{self.name} - {model_id}', supports=_COMPATIBLE_SUPPORTS)

        async def _generate(request: ModelRequest[OpenAIConfig], ctx: ModelContext) -> ModelResponse:
            client = await self._client_for(ctx.context)
            model = OpenAIModel(model_id, client, supports=info.supports, mistral=is_mistral(client))
            return await OpenAIModelHandler(model).generate(request, ctx)

        action = Model(f'{self.name}/{model_id}', _generate, config_schema=OpenAIConfig, info=info)
        drop_responses_options(action)
        return action

    def _embedder_action(self, model_id: str) -> Action:
        async def _embed(request: EmbedRequest, ctx: EmbedContext) -> EmbedResponse:
            client = await self._client_for(ctx.context)
            return await embed_texts(client, model_id, request, mistral=is_mistral(client))

        return Embedder(
            f'{self.name}/{model_id}',
            _embed,
            info=EmbedderInfo(label=f'{self.name} - {model_id}', supports=EmbedderSupports(input=['text'])),
        )

    async def list_actions(self) -> list[Action]:
        """What the server lists, as models and embedders.

        Ids containing ``embed`` (case-insensitive) are listed as embedders,
        everything else as chat models; either can still be called as the other
        kind. Duplicate ids are deduplicated in server order. A server without
        ``/models``, or one that rejects the call or returns an unexpected body,
        lists nothing and logs why; that isn't cached, so the next listing tries
        again. Model Garden has no ``/models``, so it lists nothing and any id
        resolves.
        """
        if self._list_actions_cache is not None:
            return self._list_actions_cache
        try:
            model_ids = await self._server.model_ids()
        except (APIError, GenkitError, AttributeError, TypeError, ValueError) as e:
            logger.warning(
                'Could not list models; the Dev UI shows none for this plugin', plugin=self.name, error=str(e)
            )
            return []
        seen: set[str] = set()
        actions: list[Action] = []
        for model_id in model_ids:
            if model_id in seen:
                continue
            seen.add(model_id)
            actions.append(
                self._embedder_action(model_id) if 'embed' in model_id.lower() else self._model_action(model_id)
            )
        self._list_actions_cache = actions
        return actions
