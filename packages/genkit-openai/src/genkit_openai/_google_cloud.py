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

"""Model Garden's OpenAI-compatible models on Google Cloud, as a backend for OpenAICompatible."""

import asyncio
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from openai import AsyncOpenAI

from genkit import GenkitError
from genkit.plugin_api import loop_local_client, provider_error
from genkit_openai._openai_plugin import ApiKey, _build_compatible_client, _client_kwargs, _split_tenant_headers

# Model Garden's open models are mostly regional; ModelGarden in genkit-vertexai used the same default.
DEFAULT_LOCATION = 'us-central1'
# Default namespace for OpenAICompatible(backend=GoogleCloud()) when name= isn't passed.
MODEL_GARDEN_NAME = 'modelgarden'
_SCOPES = ('https://www.googleapis.com/auth/cloud-platform',)
_LOGIN_FIX = (
    'run `gcloud auth application-default login` on your machine, '
    'or give the service account roles/aiplatform.user when running on Google Cloud'
)
# GoogleCloudServer supplies AdcToken as api_key, so client_options cannot set it.
_SET_BY_GOOGLE_CLOUD = frozenset({'api_key'})


@dataclass(frozen=True, kw_only=True)
class GoogleCloud:
    """Serve Model Garden's OpenAI-compatible models (Llama, Mistral and others) from Google Cloud.

    Pass it as ``OpenAICompatible(backend=GoogleCloud(...))``. Requests
    authenticate with application default credentials and bill the project,
    so there's no API key. Models register as ``modelgarden/<publisher>/<model>``
    by default, or ``<name>/<publisher>/<model>`` when you pass ``name=`` to
    ``OpenAICompatible``.

    Example:
        ```python
        from genkit import Genkit
        from genkit_openai import GoogleCloud, OpenAICompatible

        # 1. Model Garden through your gcloud login
        garden = OpenAICompatible(backend=GoogleCloud(project='bistro-prod'))
        ai = Genkit(plugins=[garden])

        # 2. The ref for any Model Garden model on the OpenAI-compatible endpoint
        res = await ai.generate(model=garden.model('meta/llama-3.3-70b-instruct-maas'), prompt='Suggest a dish.')
        print(res.text)
        # => Grilled salmon with lemon and dill
        ```

    Attributes:
        project: Google Cloud project. Defaults to ``GCLOUD_PROJECT``, then
            ``GOOGLE_CLOUD_PROJECT``, then the credentials' project.
        location: Google Cloud location. Defaults to ``GOOGLE_CLOUD_LOCATION``,
            then ``us-central1``.
    """

    project: str | None = None
    location: str | None = None


def resolve_project(config: GoogleCloud) -> str | None:
    """The project from the argument or the environment; None means ask the credentials."""
    return config.project or os.environ.get('GCLOUD_PROJECT') or os.environ.get('GOOGLE_CLOUD_PROJECT') or None


def resolve_location(config: GoogleCloud) -> str:
    """The location from the argument or the environment, else ``us-central1``."""
    return config.location or os.environ.get('GOOGLE_CLOUD_LOCATION') or DEFAULT_LOCATION


def model_garden_base_url(*, project: str, location: str) -> str:
    """Model Garden's OpenAI-compatible endpoint; the SDK appends ``/chat/completions``."""
    host = 'aiplatform.googleapis.com' if location == 'global' else f'{location}-aiplatform.googleapis.com'
    return f'https://{host}/v1beta1/projects/{project}/locations/{location}/endpoints/openapi'


def require_google_auth() -> None:
    """Fail at setup, on the user's line, when the google-cloud extra isn't installed.

    Raises:
        ImportError: ``google-auth`` or its ``requests`` transport isn't installed.
    """
    # Optional dependency: google-auth[requests] ships with the [google-cloud] extra only.
    try:
        import google.auth  # noqa: F401, PLC0415
        import google.auth.transport.requests  # noqa: F401, PLC0415
    except ImportError as e:
        raise ImportError(
            "OpenAICompatible(backend=GoogleCloud()) needs the google-cloud extra: uv add 'genkit-openai[google-cloud]'"
        ) from e


def _auth_errors() -> tuple[type[Exception], type[Exception], type[Exception]]:
    # Optional dependency, checked by require_google_auth at setup.
    from google.auth.exceptions import DefaultCredentialsError, RefreshError, TransportError  # noqa: PLC0415

    return DefaultCredentialsError, RefreshError, TransportError


def _missing_credentials(e: Exception) -> GenkitError:
    return GenkitError(
        status='FAILED_PRECONDITION',
        message=f'OpenAICompatible(backend=GoogleCloud()) found no Google Cloud credentials: {_LOGIN_FIX}',
        cause=e,
    )


def _refresh_failure(e: Exception, transport_error: type[Exception]) -> GenkitError:
    """Map a credential refresh failure: transient blips to UNAVAILABLE, rejected logins to FAILED_PRECONDITION."""
    if isinstance(e, transport_error) or getattr(e, 'retryable', False) or isinstance(e.__cause__, transport_error):
        return provider_error(e, status='UNAVAILABLE')
    return GenkitError(
        status='FAILED_PRECONDITION',
        message=f'OpenAICompatible(backend=GoogleCloud()) could not refresh Google Cloud credentials: {_LOGIN_FIX}',
        cause=e,
    )


def load_adc() -> tuple[Any, str | None]:  # noqa: ANN401 - google.auth credentials are untyped
    """Application default credentials, refreshed, and their project (blocking: may hit the metadata server).

    Refreshing here makes a missing or stale login fail on the first call
    with the command that fixes it, instead of as an unmapped google.auth
    error inside the SDK.

    Raises:
        GenkitError: FAILED_PRECONDITION when there are no credentials or
            they need a fresh login; UNAVAILABLE when the refresh hit a
            transient network or metadata-server failure.
    """
    # Optional dependency, checked by require_google_auth at setup.
    import google.auth  # noqa: PLC0415
    from google.auth.transport.requests import Request  # noqa: PLC0415

    default_error, refresh_error, transport_error = _auth_errors()
    try:
        credentials, project = google.auth.default(scopes=list(_SCOPES))
        credentials.refresh(Request())
    except default_error as e:
        raise _missing_credentials(e) from e
    except (transport_error, refresh_error) as e:
        raise _refresh_failure(e, transport_error) from e
    return credentials, project


class AdcToken:
    """The bearer token for each request, refreshed in a thread when it has expired.

    Passed to ``AsyncOpenAI`` as ``api_key``; the SDK awaits it before every
    request, so a long-lived server keeps one client and never sends a dead
    token.
    """

    def __init__(self, credentials: Any) -> None:  # noqa: ANN401 - google.auth credentials are untyped
        """Hold credentials that ``load_adc`` already refreshed."""
        self._credentials = credentials
        self._lock = threading.Lock()

    def _refresh_if_needed(self) -> str | None:
        """Refresh once under a thread lock so concurrent callers don't race on google-auth credentials."""
        with self._lock:
            if not self._credentials.valid:
                # Optional dependency, checked by require_google_auth at setup.
                from google.auth.transport.requests import Request  # noqa: PLC0415

                _, refresh_error, transport_error = _auth_errors()
                try:
                    self._credentials.refresh(Request())
                except (transport_error, refresh_error) as e:
                    raise _refresh_failure(e, transport_error) from e
            return self._credentials.token

    async def __call__(self) -> str:
        """A valid token, refreshing first if needed.

        Raises:
            GenkitError: FAILED_PRECONDITION when the refresh is rejected or
                yields no token; UNAVAILABLE when the refresh hit a transient
                network failure.
        """
        token: str | None = (
            self._credentials.token if self._credentials.valid else await asyncio.to_thread(self._refresh_if_needed)
        )
        if not token:
            raise GenkitError(
                status='FAILED_PRECONDITION',
                message=f'OpenAICompatible(backend=GoogleCloud()) got no Google Cloud access token: {_LOGIN_FIX}',
            )
        return token


class GoogleCloudServer:
    """Model Garden's OpenAI-compatible endpoint, authenticated with application default credentials."""

    def __init__(
        self,
        config: GoogleCloud,
        *,
        api_key: ApiKey | None,
        base_url: str | None,
        client_options: Mapping[str, Any] | None,
    ) -> None:
        """Validate Google Cloud settings at setup, on the user's line.

        Raises:
            ValueError: ``api_key`` was passed, ``base_url`` is blank, or
                ``client_options['default_headers']`` pins an ``Authorization``
                header.
            ImportError: The ``google-cloud`` extra isn't installed.
            TypeError: An unknown, reserved, or repeated ``client_options`` key.
        """
        if api_key is not None:
            raise ValueError(
                'OpenAICompatible(backend=GoogleCloud()) authenticates with Google Cloud credentials; drop api_key'
            )
        require_google_auth()
        options = _client_kwargs(
            api_key=None,
            base_url=base_url,
            client_options=client_options,
            plugin='OpenAICompatible',
            reserved=_SET_BY_GOOGLE_CLOUD,
        )
        # Pop base_url so _client() never passes it both explicitly and via **self._options.
        raw_base_url = options.pop('base_url', None)
        if raw_base_url is not None and (not isinstance(raw_base_url, str) or not raw_base_url.strip()):
            raise ValueError('OpenAICompatible(backend=GoogleCloud()) base_url must be a non-empty string when passed')
        _, pins_authorization = _split_tenant_headers(options.get('default_headers'))
        if pins_authorization:
            raise ValueError(
                'OpenAICompatible(backend=GoogleCloud()) authenticates with Google Cloud credentials; '
                "drop the Authorization header from client_options['default_headers']"
            )
        self._base_url: str | None = raw_base_url
        self._options = options
        # An explicit setting beats the environment; the credentials' project fills in last.
        self._project = resolve_project(config)
        self._location = resolve_location(config)
        self._token: AdcToken | None = None

    @loop_local_client
    def _client(self) -> AsyncOpenAI:
        # Only request_client builds the client, after _prepare set the token (and project if needed).
        base_url = self._base_url or model_garden_base_url(project=cast(str, self._project), location=self._location)
        return _build_compatible_client({**self._options, 'base_url': base_url, 'api_key': cast(AdcToken, self._token)})

    async def request_client(self, api_key: str | None) -> AsyncOpenAI:
        """The client, once credentials and project are known.

        Raises:
            GenkitError: FAILED_PRECONDITION for a ``context.secrets`` key,
                missing or stale credentials, or no project; UNAVAILABLE on a
                transient credential refresh failure.
        """
        if api_key is not None:
            raise GenkitError(
                status='FAILED_PRECONDITION',
                message=(
                    'A per-request API key from context.secrets cannot be used: '
                    'OpenAICompatible(backend=GoogleCloud()) authenticates with Google Cloud credentials.'
                ),
            )
        await self._prepare()
        return self._client()

    async def model_ids(self) -> list[str]:
        """Nothing: Model Garden's endpoint has no ``/models``, and any id resolves when called."""
        return []

    async def _prepare(self) -> None:
        """Load credentials once (in a thread: it can hit the metadata server); a failure isn't cached.

        Two first calls racing both load; the second result is equivalent, so
        there's no lock (an asyncio.Lock would bind to one event loop).
        """
        if self._token is not None:
            return
        credentials, adc_project = await asyncio.to_thread(load_adc)
        project = self._project or adc_project
        if self._base_url is None and project is None:
            raise GenkitError(
                status='FAILED_PRECONDITION',
                message=(
                    'OpenAICompatible(backend=GoogleCloud()) needs a Google Cloud project: '
                    'pass GoogleCloud(project=...), set GOOGLE_CLOUD_PROJECT, '
                    'or run `gcloud config set project PROJECT_ID`'
                ),
            )
        self._project = project
        self._token = AdcToken(credentials)
