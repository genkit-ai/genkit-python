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


"""OpenAI OpenAI API Compatible Plugin for Genkit."""

import enum
import inspect
import os
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal, TypeAlias, cast

import httpx
from openai import APIError, AsyncOpenAI
from openai.types import Model as OpenAIModelEntry
from pydantic import BaseModel

from genkit import Embedding, GenkitError, ModelResponse
from genkit.embedder import (
    EmbedContext,
    Embedder,
    EmbedderInfo,
    EmbedderSupports,
    EmbedRequest,
    EmbedResponse,
)
from genkit.model import (
    Model,
    ModelContext,
    ModelInfo,
    ModelRef,
    ModelRequest,
    ModelSupports,
)
from genkit.plugin_api import (
    Action,
    ActionKind,
    Plugin,
    loop_local_client,
)
from genkit_openai._models._audio import (
    SUPPORTED_STT_MODELS,
    SUPPORTED_TTS_MODELS,
    OpenAISttConfig,
    OpenAISTTModel,
    OpenAITtsConfig,
    OpenAITTSModel,
)
from genkit_openai._models._handler import OpenAIModelHandler
from genkit_openai._models._image import (
    SUPPORTED_IMAGE_MODELS,
    OpenAIDalleConfig,
    OpenAIGptImageConfig,
    OpenAIImageModel,
    _limit_quality_options,
)
from genkit_openai._models._mistral import (
    MISTRAL_API_KEY_ENV,
    MISTRAL_BASE_URL,
    MISTRAL_NAMESPACE,
    SUPPORTED_MISTRAL_EMBEDDERS,
    SUPPORTED_MISTRAL_MODELS,
    is_mistral,
    is_mistral_url,
    listed_capabilities,
    mistral_model_supports,
    mistral_serves_chat,
)
from genkit_openai._models._model import OpenAIModel
from genkit_openai._models._model_info import (
    RESPONSES_ONLY_MODEL_SUPPORTS,
    SUPPORTED_EMBEDDING_MODELS,
    SUPPORTED_OPENAI_MODELS,
    KnownGpt,
    get_default_openai_model_info,
)
from genkit_openai._models._responses import OpenAIResponsesModel
from genkit_openai._models._transport import (
    TRANSPORTS,
    Transport,
    check_chat_completions_tools,
    drop_responses_options,
    is_responses_only,
    resolve_transport,
)
from genkit_openai._models._utils import _base_id, reraise_openai_error
from genkit_openai._secrets import context_api_key
from genkit_openai._typing import OpenAIConfig

# Headers that tie a call to the plugin's OpenAI organization or project. A
# tenant key runs under the tenant's own account, so these are not copied.
_PLUGIN_ACCOUNT_HEADERS = frozenset({'openai-organization', 'openai-project'})

# The embeddings endpoint accepts at most 2048 inputs per request.
_MAX_EMBED_INPUTS = 2048

_CLIENT_OPTION_KEYS = frozenset(inspect.signature(AsyncOpenAI.__init__).parameters) - {'self'}


# A static key, or an async function the SDK awaits before each request (e.g. a refreshed token).
ApiKey: TypeAlias = str | Callable[[], Awaitable[str]]


def _client_kwargs(
    *,
    api_key: ApiKey | None,
    base_url: str | None,
    client_options: Mapping[str, Any] | None,
    plugin: str = 'OpenAI',
    reserved: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Merge the typed settings into ``client_options`` for ``AsyncOpenAI``.

    Args:
        api_key: Typed ``api_key`` argument; None means unset.
        base_url: Typed ``base_url`` argument; None means unset.
        client_options: Caller's ``client_options`` mapping.
        plugin: Plugin name for error messages.
        reserved: Constructor keys the backend owns itself, so callers can't set them.

    Raises:
        TypeError: A ``client_options`` key ``AsyncOpenAI`` doesn't take (or that
            the backend reserves), or ``api_key``/``base_url`` given both as an
            argument and in ``client_options``.
    """
    allowed = _CLIENT_OPTION_KEYS - reserved
    options = dict(client_options or {})
    for key in options:
        if key not in allowed:
            raise TypeError(
                f'{plugin} got an unexpected client_options key {key!r}; '
                f'AsyncOpenAI accepts {", ".join(sorted(k for k in allowed if not k.startswith("_")))}'
            )
    for name, value in (('api_key', api_key), ('base_url', base_url)):
        if value is None:
            continue
        if name in options:
            raise TypeError(f'{plugin} got {name} both as an argument and in client_options; pass it once')
        options[name] = value
    return options


def _build_compatible_client(options: Mapping[str, Any]) -> AsyncOpenAI:
    """Build an ``AsyncOpenAI`` client without inheriting ambient OpenAI org/project env vars.

    ``AsyncOpenAI`` reads ``OPENAI_ORG_ID`` and ``OPENAI_PROJECT_ID`` whenever
    ``organization`` or ``project`` isn't passed, and sends ``OpenAI-Organization``
    and ``OpenAI-Project`` headers. Clearing them unless explicitly passed keeps
    OpenAI account headers off third-party and Google Cloud endpoints.
    """
    client = AsyncOpenAI(**options)
    if options.get('organization') is None:
        client.organization = None
    if options.get('project') is None:
        client.project = None
    return client


def _split_tenant_headers(default_headers: Mapping[str, str] | None) -> tuple[dict[str, str], bool]:
    """Split ``default_headers`` into tenant-safe headers and whether ``Authorization`` is pinned."""
    plugin_headers: dict[str, str] = dict(default_headers or {})
    tenant_headers = {k: v for k, v in plugin_headers.items() if k.lower() not in _PLUGIN_ACCOUNT_HEADERS}
    pins_authorization = any(k.lower() == 'authorization' for k in plugin_headers)
    return tenant_headers, pins_authorization


def _with_tenant_key(
    client: AsyncOpenAI,
    key: str,
    *,
    tenant_headers: Mapping[str, str],
    pins_authorization: bool,
    plugin: str = 'OpenAI',
) -> AsyncOpenAI:
    """Return a copy of ``client`` that authenticates as the tenant and nothing else.

    The tenant's key picks its own organization and project, so the plugin's
    ``organization``, ``project`` (including ``OPENAI_ORG_ID`` and
    ``OPENAI_PROJECT_ID``) and the matching ``default_headers`` are left off.
    ``base_url``, timeouts, retries and other headers carry over.
    """
    if pins_authorization:
        raise GenkitError(
            status='FAILED_PRECONDITION',
            message=(
                f"{plugin}(client_options={{'default_headers': ...}}) pins an Authorization header, which would "
                'replace the context.secrets key. Drop that header to serve per-request keys.'
            ),
        )
    tenant = client.with_options(api_key=key, set_default_headers=tenant_headers)
    tenant.organization = None
    tenant.project = None
    return tenant


async def embed_texts(client: AsyncOpenAI, model: str, request: EmbedRequest, *, mistral: bool) -> EmbedResponse:
    """Call the embeddings endpoint for ``request`` and convert the reply.

    Shared by ``OpenAI`` and ``OpenAICompatible``.

    Args:
        client: The client the call goes through, already carrying its key.
        model: The id the server knows the embedder by.
        request: The Genkit embed request.
        mistral: Send Mistral's field names (``output_dimension``).

    Raises:
        GenkitError: INVALID_ARGUMENT for a non-int ``dimensions``, or the
            mapped provider error.
    """
    texts = [''.join(part.text for part in doc.content if part.text) for doc in request.input]

    # Get optional parameters (omit when None; OpenAI create() uses Omit, not None)
    dimensions: int | None = None
    encoding_format: Literal['float'] | None = None
    dim_val = request.options.get('dimensions')
    if dim_val is not None:
        # bool is an int subclass, so True would otherwise pass as 1.
        if not isinstance(dim_val, int) or isinstance(dim_val, bool):
            raise GenkitError(
                status='INVALID_ARGUMENT',
                message=f'dimensions must be an int, got {dim_val!r}',
            )
        dimensions = dim_val
    # 'base64' is deliberately not forwarded: the SDK sends base64 either
    # way and only decodes the response when it was not asked explicitly.
    if request.options.get('encodingFormat') == 'float':
        encoding_format = 'float'

    # Only set options go out; the SDK's sentinel for an unset one
    # differs across the openai versions this package supports.
    create_kwargs: dict[str, Any] = {}
    if dimensions is not None:
        if mistral:
            # Mistral names it output_dimension and rejects dimensions.
            # The SDK has no output_dimension kwarg, so it rides in extra_body.
            create_kwargs['extra_body'] = {'output_dimension': dimensions}
        else:
            create_kwargs['dimensions'] = dimensions
    if encoding_format is not None:
        create_kwargs['encoding_format'] = encoding_format
    # The embeddings endpoint rejects requests with more than
    # _MAX_EMBED_INPUTS inputs, so large batches go out in chunks.
    data: list[Any] = []
    try:
        for start in range(0, len(texts), _MAX_EMBED_INPUTS):
            response = await client.embeddings.create(
                model=model,
                input=texts[start : start + _MAX_EMBED_INPUTS],
                **create_kwargs,
            )
            data.extend(response.data)
    except APIError as e:
        reraise_openai_error(e)

    return EmbedResponse(embeddings=[Embedding(embedding=item.embedding) for item in data])


def _missing_key_error(env: str) -> GenkitError:
    # A Mistral target used to fall back to OPENAI_API_KEY; say why a key
    # that is set there no longer counts.
    ignored = (
        f"{env} is not set; OPENAI_API_KEY is set but isn't used for Mistral. "
        if env == MISTRAL_API_KEY_ENV and os.environ.get('OPENAI_API_KEY')
        else ''
    )
    return GenkitError(
        status='FAILED_PRECONDITION',
        message=(
            f'{ignored}OpenAI needs an API key: set {env} or pass OpenAI(api_key=...), '
            "or send a per-request key as context={'secrets': {'api_key': ...}}."
        ),
    )


def open_ai_name(name: str) -> str:
    """Create an OpenAI action name.

    Args:
        name: Base name for the action.

    Returns:
        The fully qualified OpenAI action name.
    """
    return f'openai/{name}'


# Only this plugin's namespace. A vertexai/ or azure/ paste is a different
# name — remapping it here would send the request to the OpenAI API.
_STRIP_PREFIXES = ('openai/',)


def _strip_ref_prefixes(name: str) -> str:
    """Peel this plugin's prefix so it is not stamped twice."""
    local = name
    changed = True
    while changed:
        changed = False
        for prefix in _STRIP_PREFIXES:
            if local.startswith(prefix):
                local = local[len(prefix) :]
                changed = True
    return local


class _ModelType(enum.Enum):
    """Classification of OpenAI model types based on name patterns."""

    EMBEDDER = 'embedder'
    IMAGE = 'image'
    TTS = 'tts'
    STT = 'stt'
    CHAT = 'chat'


def _is_gpt_image(name: str) -> bool:
    return 'gpt-image' in name


def _classify_model(name: str) -> _ModelType:
    """Classify a model name into its type based on name patterns.

    Centralizes the name-matching logic used by both resolve() and
    list_actions() to avoid inconsistencies.

    Args:
        name: The model name (with or without 'openai/' prefix).

    Returns:
        The classified model type.
    """
    name = _base_id(name)
    if 'embed' in name:
        return _ModelType.EMBEDDER
    if _is_gpt_image(name) or 'dall-e' in name:
        return _ModelType.IMAGE
    if 'tts' in name:
        return _ModelType.TTS
    if 'whisper' in name or 'transcribe' in name:
        return _ModelType.STT
    return _ModelType.CHAT


_DATED_SUFFIX = re.compile(r'-\d{4}-\d{2}-\d{2}$')


def _undated(name: str) -> str:
    """The alias of a dated snapshot id such as ``gpt-5-2025-08-07``, or the id unchanged."""
    return _DATED_SUFFIX.sub('', name)


# Ids no host serves through Chat Completions or this plugin's other endpoints.
_NON_CHAT_COMPLETIONS_PATTERN = re.compile(
    r'^gpt-[\w.-]*realtime|^(omni|text)-moderation|^gpt-live-|^sora'
    r'|^((text|code)-)?(babbage|curie|davinci)(-|:|$)|^((text|code)-)?ada(-\d{3}$|:)|^(text|code)-(similarity|search)-'
    r'|^gpt-3\.5-turbo-instruct'
)
# Ids OpenAI serves only on other APIs; compatible hosts may serve the same names on Chat Completions.
_OPENAI_UNSUPPORTED_MODEL_PATTERN = re.compile(
    r'codex|-pro\b|-cyber\b|daybreak|rosalind'
    r'|^gpt-oss-|(^|-)audio(-|$)|^computer-use|deep-research'
)
_LISTED_EXCEPTIONS = frozenset({'gpt-6-cyber'})
_OPENAI_HOST = 'api.openai.com'


def _is_openai_host(url: httpx.URL) -> bool:
    """Report whether a base URL is OpenAI's API over ``https`` on the default port.

    The host is ``api.openai.com`` or a regional ``*.api.openai.com`` host such as ``eu.api.openai.com``.
    """
    if url.scheme != 'https' or url.port is not None:
        return False
    host = url.host.rstrip('.')
    return host == _OPENAI_HOST or host.endswith(f'.{_OPENAI_HOST}')


def _is_known_unsupported(name: str, *, on_openai: bool) -> bool:
    """Report whether the host cannot serve an id through this plugin's endpoints."""
    name = _base_id(name)
    if _NON_CHAT_COMPLETIONS_PATTERN.search(name):
        return True
    if not on_openai or _undated(name) in _LISTED_EXCEPTIONS or is_responses_only(name):
        return False
    return _OPENAI_UNSUPPORTED_MODEL_PATTERN.search(name) is not None


def _is_listed(name: str, model_type: _ModelType, *, on_openai: bool) -> bool:
    """Report whether discovery lists a model id."""
    if _is_known_unsupported(name, on_openai=on_openai):
        return False
    if not on_openai:
        return True
    # OpenAI has shut down DALL-E and gpt-image-1.
    return model_type != _ModelType.IMAGE or (_is_gpt_image(name) and _undated(name) != 'gpt-image-1')


# Default ModelSupports for each multimodal model type, used as fallback when
# a model is not found in the registry.
_DEFAULT_SUPPORTS: dict[_ModelType, ModelSupports] = {
    _ModelType.IMAGE: ModelSupports(
        media=False,
        output=['media'],
        multiturn=False,
        system_role=False,
        tools=False,
    ),
    _ModelType.TTS: ModelSupports(
        media=False,
        output=['media'],
        multiturn=False,
        system_role=False,
        tools=False,
    ),
    _ModelType.STT: ModelSupports(
        media=True,
        output=['text', 'json'],
        multiturn=False,
        system_role=False,
        tools=False,
    ),
}

# Type alias for multimodal model classes.
_MultimodalModel: TypeAlias = OpenAIImageModel | OpenAITTSModel | OpenAISTTModel
_MultimodalModelConfig: TypeAlias = tuple[type[_MultimodalModel], dict[str, ModelInfo]]

# Maps multimodal model types to their class and registry.
_MULTIMODAL_CONFIG: dict[_ModelType, _MultimodalModelConfig] = {
    _ModelType.IMAGE: (OpenAIImageModel, SUPPORTED_IMAGE_MODELS),
    _ModelType.TTS: (OpenAITTSModel, SUPPORTED_TTS_MODELS),
    _ModelType.STT: (OpenAISTTModel, SUPPORTED_STT_MODELS),
}


def _get_multimodal_info(
    name: str,
    model_type: _ModelType,
    supported_models: dict[str, ModelInfo],
) -> tuple[ModelInfo, type[BaseModel]]:
    """Build the ModelInfo for a multimodal model.

    Uses registry metadata when available, falls back to default supports.

    Args:
        name: The raw model name (without the 'openai/' prefix).
        model_type: The classified model type for default supports fallback.
        supported_models: Registry of known models and their metadata.

    Returns:
        A tuple containing the ModelInfo and the config class this
        endpoint checks against.
    """
    schema = multimodal_config_class(name=name, model_type=model_type)
    if model_info := supported_models.get(name):
        return model_info, schema
    if model_info := supported_models.get(_undated(name)):
        return model_info.model_copy(update={'label': f'OpenAI - {name}'}), schema

    return ModelInfo(label=f'OpenAI - {name}', supports=_DEFAULT_SUPPORTS.get(model_type)), schema


def multimodal_config_class(*, name: str, model_type: _ModelType) -> type[BaseModel]:
    """The config class an image, TTS, or STT model checks generate() against."""
    if model_type == _ModelType.TTS:
        return OpenAITtsConfig
    if model_type == _ModelType.STT:
        return OpenAISttConfig
    if _is_gpt_image(name):
        return OpenAIGptImageConfig
    return OpenAIDalleConfig


# Dated snapshots OpenAI has shut down while their alias is still served.
_SHUT_DOWN_SNAPSHOTS = frozenset({'gpt-4o-2024-05-13'})


def _known_chat_model_info(name: str) -> ModelInfo | None:
    if info := SUPPORTED_OPENAI_MODELS.get(cast(KnownGpt, name)):
        return info
    alias = _undated(name)
    if alias == name or name in _SHUT_DOWN_SNAPSHOTS:
        return None
    if (info := SUPPORTED_OPENAI_MODELS.get(cast(KnownGpt, alias))) is None:
        return None
    supports = info.supports.model_copy(update={'constrained': None}) if info.supports else None
    return info.model_copy(update={'label': f'OpenAI - {name}', 'supports': supports})


def _chat_model_info(name: str) -> ModelInfo:
    """The ModelInfo for a chat model id, or generic info for an id the plugin does not know.

    A dated snapshot takes its catalog alias's info and stage, without constrained output, unless it is shut down.
    A Responses-only id outside the catalog gets the Responses-only supports, also without constrained output.
    """
    if info := _known_chat_model_info(name):
        return info
    if is_responses_only(name):
        supports = RESPONSES_ONLY_MODEL_SUPPORTS.model_copy(update={'constrained': None})
        return ModelInfo(label=f'OpenAI - {name}', supports=supports)
    return get_default_openai_model_info(name)


def default_openai_metadata(name: str) -> dict[str, Any]:
    return {
        'model': {'label': f'OpenAI - {name}', 'supports': {'multiturn': True}},
    }


class OpenAI(Plugin):
    """A plugin for integrating OpenAI compatible models with the Genkit framework.

    This class registers OpenAI model handlers within a registry, allowing
    interaction with supported OpenAI models.
    """

    # The class default; an instance that targets Mistral is named 'mistral'
    # (see __init__), so OpenAI and Mistral can be registered side by side.
    name = 'openai'

    @classmethod
    def gpt(cls, name: KnownGpt | str, *, config: OpenAIConfig | None = None) -> ModelRef[OpenAIConfig]:
        """Typed ref for an OpenAI chat model, e.g. ``OpenAI.gpt('gpt-5.5')``.

        Chat only: image, TTS, STT, and embedding ids validate different
        request shapes, so binding OpenAIConfig to them would let chat-only
        keys like frequency_penalty ride into the wrong endpoint.
        """
        # str(None) is 'None', and that classifies as chat, so a non-string
        # would mint a real-looking ref instead of failing here.
        if not isinstance(name, str):
            raise GenkitError(status='INVALID_ARGUMENT', message='OpenAI.gpt: model name must be a string.')
        local = _strip_ref_prefixes(name)
        if not local:
            raise GenkitError(status='INVALID_ARGUMENT', message='OpenAI.gpt: model name is required.')
        model_type = _classify_model(local)
        if model_type != _ModelType.CHAT:
            kind = {
                _ModelType.EMBEDDER: 'an embedder',
                _ModelType.IMAGE: 'an image model',
                _ModelType.TTS: 'a tts model',
                _ModelType.STT: 'an stt model',
            }[model_type]
            raise GenkitError(
                status='INVALID_ARGUMENT',
                message=(
                    f"OpenAI.gpt: '{local}' is {kind}; it does not take "
                    f"OpenAIConfig. Pass it as a string ('openai/{local}')."
                ),
            )
        return ModelRef(name=f'openai/{local}', config_schema=OpenAIConfig, config=config)

    @classmethod
    def responses_model(cls, name: KnownGpt | str, *, config: OpenAIConfig | None = None) -> ModelRef[OpenAIConfig]:
        """Typed ref for an OpenAI chat model served over the Responses API, e.g. ``OpenAI.responses_model('gpt-5.5')``.

        The same as ``OpenAI.gpt(name, config=OpenAIConfig(transport='responses', ...))``.
        A request's own ``config={'transport': 'chat_completions'}`` still wins.

        Raises:
            GenkitError: INVALID_ARGUMENT for a name ``gpt()`` rejects, or a
                ``config`` that sets ``transport='chat_completions'``.
        """
        ref = cls.gpt(name, config=config)
        if config is not None and config.transport == 'chat_completions':
            raise GenkitError(
                status='INVALID_ARGUMENT',
                message=(
                    "OpenAI.responses_model got config transport='chat_completions'; "
                    'use OpenAI.gpt() for Chat Completions.'
                ),
            )
        pinned = (config or OpenAIConfig()).model_copy(update={'transport': 'responses'})
        return ModelRef(name=ref.name, config_schema=OpenAIConfig, config=pinned)

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        client_options: Mapping[str, Any] | None = None,
        provider: Literal['mistral'] | None = None,
        transport: Transport | None = None,
    ) -> None:
        """Initializes the OpenAI plugin.

        Args:
            api_key: OpenAI API key. Defaults to ``OPENAI_API_KEY``, or
                ``MISTRAL_API_KEY`` when the target is Mistral.
            base_url: OpenAI API base URL up to and including ``/v1``, e.g.
                ``https://openrouter.ai/api/v1``; the SDK appends
                ``/chat/completions``. Defaults to ``OPENAI_BASE_URL``, then the
                public API; with ``provider='mistral'``, ``https://api.mistral.ai/v1``
                (``OPENAI_BASE_URL`` is not read then).
            client_options: Other ``AsyncOpenAI`` settings, such as
                ``organization``, ``project``, ``timeout``, ``max_retries``,
                ``default_headers``, or ``http_client``.
            provider: ``'mistral'`` sends Mistral's field names whatever the
                host, for a gateway in front of Mistral. Without it they go
                out only when ``base_url`` is one of Mistral's own hosts.
                Either way, a Mistral target is named ``mistral``: its
                actions are ``mistral/<id>``, it registers Mistral's catalog
                instead of OpenAI's, and it can sit beside an ``OpenAI()``.
                ``Mistral()`` is the same plugin.
            transport: The OpenAI API for every chat model of this plugin:
                ``'chat_completions'`` or ``'responses'``. A request's
                ``config={'transport': ...}`` wins. Unset, models OpenAI
                serves only on the Responses API use it, and the rest use
                Chat Completions.

        Raises:
            TypeError: If ``client_options`` has a key ``AsyncOpenAI`` doesn't
                take, or repeats ``api_key`` or ``base_url``.
            ValueError: If ``provider`` is not ``'mistral'`` or None, or
                ``transport`` is not one of the two APIs or is
                ``'responses'`` for a Mistral target.
        """
        if provider not in (None, 'mistral'):
            raise ValueError(f"OpenAI got provider={provider!r}; the only provider it knows is 'mistral'")
        if transport is not None and transport not in TRANSPORTS:
            raise ValueError(f"OpenAI got transport={transport!r}; use 'chat_completions' or 'responses'")
        self._transport: Transport | None = transport
        self._provider = provider
        options = _client_kwargs(api_key=api_key, base_url=base_url, client_options=client_options)
        if provider == 'mistral' and options.get('base_url') is None:
            # Else the SDK's default, api.openai.com, would get the Mistral key
            # and Mistral's field names.
            options['base_url'] = MISTRAL_BASE_URL
        self._options = options
        # Mistral's models live under mistral/<id>, as in JS and Dart, so an
        # OpenAI plugin and a Mistral one don't clash.
        self.name = MISTRAL_NAMESPACE if self._targets_mistral() else 'openai'
        if transport == 'responses' and self._targets_mistral():
            raise ValueError("OpenAI got transport='responses' for a Mistral target; Mistral serves Chat Completions")
        self._plugin_api_key: str | None = options.get('api_key')
        self._tenant_headers, self._pins_authorization = _split_tenant_headers(options.get('default_headers'))
        self._list_actions_cache: list[Action] | None = None
        # Supports read from Mistral's /models capabilities, so a listed model
        # resolves with the info it was listed with.
        self._listed_supports: dict[str, ModelSupports] = {}

    def _action_name(self, name: str) -> str:
        """``name`` in this plugin's namespace: ``openai/<id>`` or ``mistral/<id>``."""
        return f'{self.name}/{name}'

    def _mistral_supports(self, name: str) -> ModelSupports:
        """Catalog supports for a Mistral model, else what /models listed, else the text-only default."""
        if name in SUPPORTED_MISTRAL_MODELS or name not in self._listed_supports:
            return mistral_model_supports(name)
        return self._listed_supports[name]

    def _chat_info(self, name: str) -> ModelInfo:
        """Info for a chat model on this plugin's target, Mistral's or OpenAI's."""
        if self._targets_mistral():
            known = SUPPORTED_MISTRAL_MODELS.get(name)
            return ModelInfo(
                label=known.label if known is not None else f'Mistral - {name}',
                supports=self._mistral_supports(name),
            )
        return _chat_model_info(name)

    def _targets_mistral(self) -> bool:
        """Whether calls go to Mistral's API: ``provider='mistral'`` or a Mistral base URL."""
        if self._provider == 'mistral':
            return True
        # The SDK's own fallback when base_url isn't given.
        base_url = self._options.get('base_url') or os.environ.get('OPENAI_BASE_URL')
        return bool(base_url) and is_mistral_url(base_url)

    def _key_env(self) -> str:
        """The variable the plugin key falls back to. Mistral's, so an OpenAI key never goes to Mistral."""
        return MISTRAL_API_KEY_ENV if self._targets_mistral() else 'OPENAI_API_KEY'

    def _uses_mistral_names(self, client: AsyncOpenAI) -> bool:
        return self._provider == 'mistral' or is_mistral(client)

    @loop_local_client
    def _runtime_client(self) -> AsyncOpenAI:
        options: dict[str, Any] = self._options
        if self._plugin_api_key is None and self._targets_mistral():
            # Otherwise the SDK reads OPENAI_API_KEY and sends it to Mistral,
            # so an unset MISTRAL_API_KEY must not reach it as api_key=None.
            key = os.environ.get(MISTRAL_API_KEY_ENV)
            if not key:
                raise _missing_key_error(MISTRAL_API_KEY_ENV)
            options = {**options, 'api_key': key}
        return AsyncOpenAI(**options)

    @loop_local_client
    def _tenant_only_client(self) -> AsyncOpenAI:
        # Only used when the plugin has no key of its own. Its placeholder key is
        # never sent: every call through it swaps in the caller's key first.
        params: dict[str, Any] = {**self._options, 'api_key': 'unset'}
        return AsyncOpenAI(**params)

    def _has_plugin_key(self) -> bool:
        return bool(self._plugin_api_key or os.environ.get(self._key_env()))

    async def init(self) -> list[Action]:
        """Initialize plugin.

        Returns:
            Actions for built-in OpenAI models, embedders, image, TTS, and STT;
            for a Mistral target, Mistral's chat models and embedders instead.
        """
        actions = []

        if self._targets_mistral():
            actions.extend(self._create_model_action(name) for name in SUPPORTED_MISTRAL_MODELS)
            actions.extend(self._create_embedder_action(name) for name in SUPPORTED_MISTRAL_EMBEDDERS)
            return actions

        # Add known chat models.
        for name in SUPPORTED_OPENAI_MODELS:
            actions.append(self._create_model_action(name))

        # Add known embedders.
        for name in SUPPORTED_EMBEDDING_MODELS:
            actions.append(self._create_embedder_action(name))

        # Add multimodal models (Image, TTS, STT).
        for model_type, (model_class, supported_models) in _MULTIMODAL_CONFIG.items():
            for name in supported_models:
                actions.append(
                    self._create_multimodal_action(
                        name,
                        model_class,
                        supported_models,
                        model_type,
                    )
                )

        return actions

    def get_model_info(self, name: str) -> dict[str, Any] | None:
        """Retrieves metadata and supported features for the specified model.

        This method looks up the model's information from a predefined list
        of supported OpenAI-compatible models or provides default information.

        Returns:
            A dictionary containing the model's 'label' and 'supports'
            features, or None if no information can be found (though typically,
            a default is provided). The 'supports' key contains a dictionary representing
            the model's capabilities (e.g., tools, streaming).
        """
        info = self._chat_info(name)
        supports = info.supports.model_dump(by_alias=True, exclude_none=True) if info.supports else {}
        return {
            'label': info.label,
            'supports': supports,
        }

    async def resolve(self, action_type: ActionKind, name: str) -> Action | None:
        """Resolve an action by creating and returning an Action object.

        Uses name-based pattern matching (mirroring JS implementation) to
        route to the correct model type: image, TTS, STT, embedder, or chat.
        A Mistral target serves only chat models and embedders, so an id is
        never routed to OpenAI's image or audio endpoints there.

        Args:
            action_type: The kind of action to resolve.
            name: The id without the plugin's ``openai/`` or ``mistral/`` prefix.

        Returns:
            Action object if found, None otherwise.
        """
        if self._targets_mistral():
            if action_type == ActionKind.EMBEDDER:
                return self._create_embedder_action(name)
            if action_type == ActionKind.MODEL:
                return self._create_model_action(name)
            return None

        if action_type == ActionKind.EMBEDDER:
            if _classify_model(name) != _ModelType.EMBEDDER:
                return None
            return self._create_embedder_action(name)

        if action_type == ActionKind.MODEL:
            model_type = _classify_model(name)
            if model_type == _ModelType.EMBEDDER:
                return None  # Embedders should not be resolved as models.
            if model_type in _MULTIMODAL_CONFIG:
                model_class, supported_models = _MULTIMODAL_CONFIG[model_type]
                return self._create_multimodal_action(name, model_class, supported_models, model_type)
            return self._create_model_action(name)

        return None

    def _client_for_call(self, request: ModelRequest, ctx: ModelContext) -> AsyncOpenAI:
        """The plugin's client, or a copy carrying the caller's ``context.secrets`` key.

        A tenant who passed their own key is the one who should be billed. The
        copy shares the plugin client's connection pool, and concurrent tenants
        each get their own copy instead of swapping the key on a shared client.
        A plugin built without a key serves only callers who bring one.
        """
        return self._client_for_context(ctx.context)

    def _client_for_context(self, context: dict[str, Any]) -> AsyncOpenAI:
        key = context_api_key(context)
        if self._has_plugin_key():
            client = self._runtime_client()
            return self._with_tenant_key(client, key) if key else client
        if key is None:
            raise _missing_key_error(self._key_env())
        return self._with_tenant_key(self._tenant_only_client(), key)

    def _with_tenant_key(self, client: AsyncOpenAI, key: str) -> AsyncOpenAI:
        """A copy of ``client`` that authenticates as the tenant and nothing else.

        The tenant's key picks its own organization and project, so the
        plugin's ``organization``, ``project`` (including ``OPENAI_ORG_ID`` and
        ``OPENAI_PROJECT_ID``) and the matching ``default_headers`` are left
        off. Sent with a foreign key they fail with 401, or bill the plugin's
        project when the tenant is a member. ``base_url``, timeouts, retries
        and other headers carry over.
        """
        return _with_tenant_key(
            client,
            key,
            tenant_headers=self._tenant_headers,
            pins_authorization=self._pins_authorization,
            plugin='OpenAI',
        )

    def _embed_client(self, context: dict[str, Any]) -> AsyncOpenAI:
        """Same key order as models: ``context.secrets``, then the plugin key.

        ``Genkit.embed(context=...)`` carries the tenant key here.
        """
        return self._client_for_context(context)

    def _create_model_action(self, name: str) -> Action:
        """Create an Action object for an OpenAI model.

        Args:
            name: The model id as received (no plugin-prefix stripping).

        Returns:
            Action object for the model.
        """
        info = self._chat_info(name)

        async def _generate(request: ModelRequest[OpenAIConfig], ctx: ModelContext) -> ModelResponse:
            client = self._client_for_call(request, ctx)
            if not self._uses_mistral_names(client):
                config = OpenAIModel._normalize_config(request.config or {})
                wire_model = config.model or config.version or name
                on_openai = _is_openai_host(client.base_url)
                transport = resolve_transport(
                    requested=config.transport,
                    plugin_default=self._transport,
                    model=wire_model,
                    on_openai=on_openai,
                )
                if transport == 'responses':
                    return await OpenAIResponsesModel(name, client, supports=info.supports).generate(request, ctx)
                check_chat_completions_tools(
                    model=wire_model,
                    request=request,
                    on_openai=on_openai,
                    supports=_chat_model_info(wire_model).supports,
                )
            openai_model = OpenAIModelHandler(
                OpenAIModel(
                    name,
                    client,
                    supports=info.supports,
                    mistral=self._uses_mistral_names(client),
                    # Only OpenAI requires an object root.
                    object_schema_root=not self._uses_mistral_names(client),
                    offers_responses=not self._uses_mistral_names(client),
                )
            )
            return await openai_model.generate(request, ctx)

        action = Model(
            self._action_name(name),
            _generate,
            config_schema=OpenAIConfig,
            info=info,
        )
        if self._targets_mistral():
            drop_responses_options(action)
        return action

    def _create_multimodal_action(
        self,
        name: str,
        model_class: type[_MultimodalModel],
        supported_models: dict[str, ModelInfo],
        model_type: _ModelType,
    ) -> Action:
        """Create an Action for a multimodal model (image, TTS, or STT).

        Args:
            name: The model id as received (no plugin-prefix stripping).
            model_class: The model class to instantiate.
            supported_models: Registry of known models and their metadata.
            model_type: The classified model type for default metadata fallback.

        Returns:
            Action object for the model.
        """
        info, config_schema = _get_multimodal_info(name, model_type, supported_models)

        async def _generate(request: ModelRequest, ctx: ModelContext) -> ModelResponse:
            model_instance = model_class(name, self._client_for_call(request, ctx))
            return await model_instance.generate(request, ctx)

        action = Model(
            self._action_name(name),
            _generate,
            config_schema=config_schema,
            info=info,
        )
        if config_schema is OpenAIGptImageConfig:
            _limit_quality_options(name, cast(dict[str, Any], action.metadata['model'])['customOptions'])
        return action

    def _create_embedder_action(self, name: str) -> Action:
        """Create an Action object for an OpenAI embedder.

        Args:
            name: The embedder id as received (no plugin-prefix stripping).

        Returns:
            Action object for the embedder.
        """
        if self._targets_mistral():
            # No dimensions for an embedder outside the catalog: Mistral's differ.
            embedder_info = SUPPORTED_MISTRAL_EMBEDDERS.get(
                name, {'label': f'Mistral Embedding - {name}', 'supports': {'input': ['text']}}
            )
        else:
            embedder_info = SUPPORTED_EMBEDDING_MODELS.get(
                name,
                {
                    'label': f'OpenAI Embedding - {name}',
                    'dimensions': 1536,
                    'supports': {'input': ['text']},
                },
            )

        async def embed_fn(request: EmbedRequest, ctx: EmbedContext) -> EmbedResponse:
            """Embedder function that calls OpenAI embeddings API."""
            client = self._embed_client(ctx.context)
            return await embed_texts(client, name, request, mistral=self._uses_mistral_names(client))

        return Embedder(
            self._action_name(name),
            embed_fn,
            info=EmbedderInfo(
                label=embedder_info['label'],
                supports=EmbedderSupports(input=embedder_info['supports']['input']),
                dimensions=embedder_info.get('dimensions'),
            ),
        )

    async def list_actions(self) -> list[Action]:
        """Generate a list of available actions or models.

        Uses pattern matching on model names (mirroring the JS implementation)
        to categorize models as embedders, image generators, TTS, STT, or chat.
        A Mistral target reads each entry's ``capabilities`` instead, as the JS
        and Dart plugins do: ids with ``embed`` are embedders, entries with
        ``completion_chat`` are chat models with tools and media from
        ``function_calling`` and ``vision``, and the rest (OCR, moderation,
        transcription, speech) are skipped.

        Returns:
            list[Action]: A list of Action objects. Empty for a
            plugin without its own key: listing models needs one, and the
            built-in catalog ``init`` registers is already in the Dev UI.
        """
        if not self._has_plugin_key():
            return []
        if self._list_actions_cache is not None:
            return self._list_actions_cache

        actions: list[Action] = []
        client = self._runtime_client()
        on_openai = _is_openai_host(client.base_url)
        try:
            models_ = await client.models.list()
        except APIError as e:
            reraise_openai_error(e)
        models: list[OpenAIModelEntry] = models_.data
        if self._targets_mistral():
            actions = self._list_mistral_actions(models)
            self._list_actions_cache = actions
            return actions
        for model in models:
            name = model.id
            model_type = _classify_model(name)
            if not _is_listed(name, model_type, on_openai=on_openai):
                continue
            if model_type == _ModelType.EMBEDDER:
                actions.append(self._create_embedder_action(name))
            elif model_type in _DEFAULT_SUPPORTS:
                model_class, supported_models = _MULTIMODAL_CONFIG[model_type]
                actions.append(self._create_multimodal_action(name, model_class, supported_models, model_type))
            else:
                actions.append(self._create_model_action(name))
        self._list_actions_cache = actions
        return actions

    def _list_mistral_actions(self, models: list[OpenAIModelEntry]) -> list[Action]:
        """Actions for the entries of Mistral's ``/models``, by their ``capabilities``."""
        actions: list[Action] = []
        for model in models:
            name = model.id
            if 'embed' in name:
                actions.append(self._create_embedder_action(name))
                continue
            capabilities = listed_capabilities(model)
            if not mistral_serves_chat(name, capabilities):
                continue
            if capabilities is not None and name not in SUPPORTED_MISTRAL_MODELS:
                self._listed_supports[name] = mistral_model_supports(name, capabilities)
            actions.append(self._create_model_action(name))
        return actions


class Mistral(OpenAI):
    """Mistral's models through its OpenAI-compatible API, under ``mistral/``.

    The same as ``OpenAI(provider='mistral')``: ``mistral/<id>`` names, as in
    the JS and Dart plugins, Mistral's catalog, the key from ``api_key=`` or
    ``MISTRAL_API_KEY``, and ``https://api.mistral.ai/v1`` unless ``base_url``
    names another host, such as a gateway in front of Mistral.

    Example:
        ```python
        ai = Genkit(plugins=[OpenAI(), Mistral()])
        res = await ai.generate(model=Mistral.model('mistral-small-latest'), prompt='Name a bakery.')
        ```
    """

    name = MISTRAL_NAMESPACE

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        client_options: Mapping[str, Any] | None = None,
    ) -> None:
        """Initializes the Mistral plugin.

        Args:
            api_key: Mistral API key. Defaults to ``MISTRAL_API_KEY``.
            base_url: API base URL up to and including ``/v1``. Defaults to
                ``https://api.mistral.ai/v1``.
            client_options: Other ``AsyncOpenAI`` settings, as for ``OpenAI``.
        """
        super().__init__(api_key=api_key, base_url=base_url, client_options=client_options, provider='mistral')

    @classmethod
    def model(cls, name: str, *, config: OpenAIConfig | None = None) -> ModelRef[OpenAIConfig]:
        """Typed ref for a Mistral chat model, e.g. ``Mistral.model('mistral-small-latest')``."""
        if not isinstance(name, str):
            raise GenkitError(status='INVALID_ARGUMENT', message='Mistral.model: model name must be a string.')
        local = name.removeprefix(f'{MISTRAL_NAMESPACE}/')
        if not local:
            raise GenkitError(status='INVALID_ARGUMENT', message='Mistral.model: model name is required.')
        return ModelRef(name=f'{MISTRAL_NAMESPACE}/{local}', config_schema=OpenAIConfig, config=config)

    @classmethod
    def gpt(cls, name: KnownGpt | str, *, config: OpenAIConfig | None = None) -> ModelRef[OpenAIConfig]:
        """Not for Mistral: refs from it name OpenAI's models. Use :meth:`model`."""
        raise GenkitError(
            status='INVALID_ARGUMENT',
            message=f"Mistral.gpt names OpenAI's models; use Mistral.model({name!r}) for mistral/{name}.",
        )

    @classmethod
    def responses_model(cls, name: KnownGpt | str, *, config: OpenAIConfig | None = None) -> ModelRef[OpenAIConfig]:
        """Not for Mistral: Mistral serves Chat Completions only. Use :meth:`model`."""
        raise GenkitError(
            status='INVALID_ARGUMENT',
            message=f'Mistral serves Chat Completions only; use Mistral.model({name!r}) for mistral/{name}.',
        )


__all__ = ['Mistral', 'OpenAI']
