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

"""OpenAICompatible(backend=GoogleCloud()): Model Garden's OpenAI-compatible models, against a fake endpoint."""

import asyncio
import builtins
import json
import threading
from collections.abc import Iterator
from dataclasses import FrozenInstanceError
from typing import Any, cast
from unittest.mock import MagicMock, patch

import httpx
import pytest
from genkit_middleware import Retry
from genkit_openai import GoogleCloud, OpenAI, OpenAICompatible
from genkit_openai._google_cloud import AdcToken, load_adc, model_garden_base_url
from google.auth.exceptions import DefaultCredentialsError, RefreshError, TransportError

from genkit import Genkit, GenkitError

LLAMA = 'meta/llama-3.3-70b-instruct-maas'
_ENV = (
    'GCLOUD_PROJECT',
    'GOOGLE_CLOUD_PROJECT',
    'GOOGLE_CLOUD_LOCATION',
    'OPENAI_API_KEY',
    'OPENAI_ORG_ID',
    'OPENAI_PROJECT_ID',
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)


FAKE_TOKEN = 'adc-token'  # noqa: S105 - test double, not a credential


def _credentials() -> MagicMock:
    credentials = MagicMock(name='adc-credentials')
    credentials.valid = True
    credentials.token = FAKE_TOKEN
    return credentials


@pytest.fixture(autouse=True)
def fake_adc() -> Iterator[MagicMock]:
    """Stands in for the machine's ADC so no test reads real credentials or calls Google."""
    with patch('genkit_openai._google_cloud.load_adc', return_value=(_credentials(), None)) as adc:
        yield adc


class FakeGarden:
    """Answers chat completions like Model Garden's OpenAI-compatible endpoint, and records requests."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                'id': 'chatcmpl-1',
                'object': 'chat.completion',
                'created': 0,
                'model': body['model'],
                'choices': [
                    {'index': 0, 'message': {'role': 'assistant', 'content': 'Grilled salmon'}, 'finish_reason': 'stop'}
                ],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
            },
        )


def _garden(server: FakeGarden, **config: Any) -> OpenAICompatible:  # noqa: ANN401
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(server.handler))
    return OpenAICompatible(backend=GoogleCloud(**config), client_options={'http_client': http_client})


@pytest.mark.asyncio
async def test_generate_goes_to_model_gardens_endpoint_with_the_adc_token() -> None:
    """`modelgarden/<publisher>/<model>` posts to the project's openapi endpoint with a Google bearer token."""
    server = FakeGarden()
    garden = _garden(server, project='bistro-prod', location='us-east5')
    ai = Genkit(plugins=[garden])

    response = await ai.generate(model=garden.model(LLAMA), prompt='Suggest a dish.')

    assert response.text == 'Grilled salmon'
    request = server.requests[-1]
    assert str(request.url) == (
        'https://us-east5-aiplatform.googleapis.com/v1beta1/projects/bistro-prod/locations/us-east5/endpoints/openapi'
        '/chat/completions'
    )
    assert request.headers['authorization'] == 'Bearer adc-token'
    assert json.loads(request.content)['model'] == LLAMA


def test_refs_are_modelgarden_publisher_model() -> None:
    """The ref helper gives the same refs genkit-vertexai's ModelGarden used for these models."""
    garden = OpenAICompatible(backend=GoogleCloud(project='p'))

    assert garden.name == 'modelgarden'
    assert garden.model(LLAMA).name == f'modelgarden/{LLAMA}'


@pytest.mark.parametrize(
    ('location', 'url'),
    [
        (
            'us-central1',
            'https://us-central1-aiplatform.googleapis.com/v1beta1/projects/p/locations/us-central1/endpoints/openapi',
        ),
        ('global', 'https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/endpoints/openapi'),
    ],
)
def test_endpoint_url_per_location(location: str, url: str) -> None:
    """Regional endpoints carry the region in the host; the global one doesn't."""
    assert model_garden_base_url(project='p', location=location) == url


@pytest.mark.asyncio
async def test_location_defaults_to_us_central1_and_project_to_adc(fake_adc: MagicMock) -> None:
    """With nothing set, the project comes from the credentials and the location is us-central1."""
    fake_adc.return_value = (_credentials(), 'adc-project')
    server = FakeGarden()
    ai = Genkit(plugins=[_garden(server)])

    await ai.generate(model=f'modelgarden/{LLAMA}', prompt='hi')
    await ai.generate(model=f'modelgarden/{LLAMA}', prompt='hi')

    fake_adc.assert_called_once()
    assert server.requests[-1].url.host == 'us-central1-aiplatform.googleapis.com'
    assert '/projects/adc-project/' in server.requests[-1].url.path


@pytest.mark.asyncio
async def test_env_project_and_location(monkeypatch: pytest.MonkeyPatch) -> None:
    """GCLOUD_PROJECT wins over GOOGLE_CLOUD_PROJECT; GOOGLE_CLOUD_LOCATION sets the region."""
    monkeypatch.setenv('GCLOUD_PROJECT', 'from-gcloud')
    monkeypatch.setenv('GOOGLE_CLOUD_PROJECT', 'from-google-cloud')
    monkeypatch.setenv('GOOGLE_CLOUD_LOCATION', 'europe-west4')
    server = FakeGarden()
    ai = Genkit(plugins=[_garden(server)])

    await ai.generate(model=f'modelgarden/{LLAMA}', prompt='hi')

    assert str(server.requests[-1].url).startswith(
        'https://europe-west4-aiplatform.googleapis.com/v1beta1/projects/from-gcloud/locations/europe-west4/'
    )


@pytest.mark.asyncio
async def test_no_project_anywhere_fails_with_the_fix(fake_adc: MagicMock) -> None:
    """No project is a setup problem: FAILED_PRECONDITION naming three ways to set one."""
    fake_adc.return_value = (_credentials(), None)
    server = FakeGarden()
    ai = Genkit(plugins=[_garden(server)])

    response = await ai.generate(model=f'modelgarden/{LLAMA}', prompt='hi')

    assert response.error is not None
    assert response.error.status == 'FAILED_PRECONDITION'
    assert 'GOOGLE_CLOUD_PROJECT' in response.error.message
    assert server.requests == []


@pytest.mark.asyncio
async def test_missing_credentials_fail_and_are_retried_after_login(fake_adc: MagicMock) -> None:
    """A failed credential load surfaces as FAILED_PRECONDITION and isn't cached."""
    fake_adc.side_effect = [GenkitError(status='FAILED_PRECONDITION', message='no creds'), (_credentials(), None)]
    server = FakeGarden()
    ai = Genkit(plugins=[_garden(server, project='p')])

    first = await ai.generate(model=f'modelgarden/{LLAMA}', prompt='hi')
    second = await ai.generate(model=f'modelgarden/{LLAMA}', prompt='hi')

    assert first.error is not None and first.error.status == 'FAILED_PRECONDITION'
    assert second.text == 'Grilled salmon'
    assert fake_adc.call_count == 2


@pytest.mark.asyncio
async def test_secrets_key_is_refused_before_loading_credentials(fake_adc: MagicMock) -> None:
    """A context.secrets key can't bill a Google Cloud project, so the call fails without touching ADC."""
    server = FakeGarden()
    ai = Genkit(plugins=[_garden(server, project='p')])

    response = await ai.generate(
        model=f'modelgarden/{LLAMA}', prompt='hi', context={'secrets': {'api_key': 'sk-tenant'}}
    )

    assert response.error is not None
    assert response.error.status == 'FAILED_PRECONDITION'
    assert 'Google Cloud credentials' in response.error.message
    assert 'sk-tenant' not in response.error.message
    fake_adc.assert_not_called()
    assert server.requests == []


@pytest.mark.asyncio
async def test_lists_nothing_and_calls_no_models_endpoint() -> None:
    """Model Garden has no /models, so the Dev UI lists nothing for it and no request goes out."""
    server = FakeGarden()
    garden = _garden(server, project='p')

    assert await garden.list_actions() == []
    assert server.requests == []


@pytest.mark.asyncio
async def test_runs_beside_openai_and_a_named_compatible_server() -> None:
    """modelgarden/, openai/ and a named server's namespace don't collide."""
    garden_server = FakeGarden()
    ai = Genkit(
        plugins=[
            OpenAI(api_key='sk-openai'),
            OpenAICompatible(name='openrouter', base_url='https://openrouter.ai/api/v1', api_key='sk-or'),
            _garden(garden_server, project='p'),
        ]
    )

    await ai.generate(model=f'modelgarden/{LLAMA}', prompt='hi')

    assert json.loads(garden_server.requests[-1].content)['model'] == LLAMA
    assert await ai.lookup_model('openrouter/meta-llama/llama-3.3-70b-instruct') is not None
    assert await ai.lookup_model('openai/gpt-4o') is not None


@pytest.mark.asyncio
async def test_base_url_overrides_the_endpoint() -> None:
    """base_url replaces the derived endpoint, e.g. for Private Service Connect; auth stays Google's."""
    server = FakeGarden()
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(server.handler))
    garden = OpenAICompatible(
        backend=GoogleCloud(project='p'),
        base_url='https://psc.example.internal/v1',
        client_options={'http_client': http_client},
    )
    ai = Genkit(plugins=[garden])

    await ai.generate(model=f'modelgarden/{LLAMA}', prompt='hi')

    assert str(server.requests[-1].url) == 'https://psc.example.internal/v1/chat/completions'
    assert server.requests[-1].headers['authorization'] == 'Bearer adc-token'


@pytest.mark.parametrize(
    ('name', 'expected'),
    [(None, 'modelgarden'), ('modelgarden', 'modelgarden'), ('vertex', 'vertex')],
)
def test_name_defaults_to_modelgarden_and_accepts_custom_names(name: str | None, expected: str) -> None:
    """With GoogleCloud the namespace defaults to modelgarden, and any other valid name is allowed."""
    garden = OpenAICompatible(backend=GoogleCloud(project='p'), name=name)

    assert garden.name == expected
    assert garden.model(LLAMA).name == f'{expected}/{LLAMA}'


@pytest.mark.asyncio
async def test_custom_names_allow_multiple_google_cloud_instances() -> None:
    """Custom names let two Google Cloud regions or projects run side by side in one app."""
    us_server, eu_server = FakeGarden(), FakeGarden()
    us = OpenAICompatible(
        name='garden-us',
        backend=GoogleCloud(project='us-proj', location='us-central1'),
        client_options={'http_client': httpx.AsyncClient(transport=httpx.MockTransport(us_server.handler))},
    )
    eu = OpenAICompatible(
        name='garden-eu',
        backend=GoogleCloud(project='eu-proj', location='europe-west4'),
        client_options={'http_client': httpx.AsyncClient(transport=httpx.MockTransport(eu_server.handler))},
    )
    ai = Genkit(plugins=[us, eu])

    await ai.generate(model=us.model(LLAMA), prompt='hi')
    await ai.generate(model=eu.model(LLAMA), prompt='hi')

    assert str(us_server.requests[-1].url).startswith(
        'https://us-central1-aiplatform.googleapis.com/v1beta1/projects/us-proj/locations/us-central1/'
    )
    assert str(eu_server.requests[-1].url).startswith(
        'https://europe-west4-aiplatform.googleapis.com/v1beta1/projects/eu-proj/locations/europe-west4/'
    )
    assert json.loads(us_server.requests[-1].content)['model'] == LLAMA
    assert json.loads(eu_server.requests[-1].content)['model'] == LLAMA


@pytest.mark.parametrize('bad_name', ['', 'garden/eu'])
def test_invalid_name_with_google_cloud_raises(bad_name: str) -> None:
    """Custom names with GoogleCloud still enforce the single-segment namespace rule."""
    with pytest.raises(ValueError, match='non-empty string without'):
        OpenAICompatible(backend=GoogleCloud(project='p'), name=bad_name)


def test_api_key_with_google_cloud_raises() -> None:
    """An API key can't authenticate a Google Cloud call, so passing one fails at setup."""
    with pytest.raises(ValueError, match='drop api_key'):
        OpenAICompatible(backend=GoogleCloud(project='p'), **cast(Any, {'api_key': 'sk-x'}))


def test_client_options_reserves_api_key_and_rejects_duplicate_base_url() -> None:
    """GoogleCloud owns api_key, and base_url passed twice fails at setup instead of on first generate."""
    with pytest.raises(TypeError, match="unexpected client_options key 'api_key'"):
        OpenAICompatible(backend=GoogleCloud(project='p'), client_options={'api_key': 'sk-x'})

    with pytest.raises(TypeError, match='base_url both as an argument and in client_options'):
        OpenAICompatible(
            backend=GoogleCloud(project='p'),
            base_url='https://a.example.internal/v1',
            client_options={'base_url': 'https://b.example.internal/v1'},
        )


@pytest.mark.asyncio
async def test_client_options_base_url_overrides_endpoint_cleanly() -> None:
    """base_url supplied only via client_options overrides the derived URL without colliding on AsyncOpenAI."""
    server = FakeGarden()
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(server.handler))
    garden = OpenAICompatible(
        backend=GoogleCloud(project='p'),
        client_options={'base_url': 'https://psc.example.internal/v1', 'http_client': http_client},
    )
    ai = Genkit(plugins=[garden])

    await ai.generate(model=garden.model(LLAMA), prompt='hi')

    assert str(server.requests[-1].url) == 'https://psc.example.internal/v1/chat/completions'
    assert server.requests[-1].headers['authorization'] == 'Bearer adc-token'


def test_backend_must_be_google_cloud() -> None:
    """A backend that isn't GoogleCloud fails at setup."""
    with pytest.raises(TypeError, match='GoogleCloud'):
        OpenAICompatible(backend=cast(Any, 'google_cloud'))


def test_backend_rejects_google_cloud_from_another_package() -> None:
    """Passing another plugin's GoogleCloud names the module and tells the caller where to import it."""
    foreign_google_cloud = type('GoogleCloud', (), {'__module__': 'genkit_anthropic._google_cloud'})()

    with pytest.raises(
        TypeError,
        match=r'genkit_anthropic\._google_cloud\.GoogleCloud; import GoogleCloud from genkit_openai',
    ):
        OpenAICompatible(backend=cast(Any, foreign_google_cloud))


def test_google_cloud_is_frozen() -> None:
    """GoogleCloud is a frozen value, so one instance can be shared safely."""
    backend = GoogleCloud(project='bistro-prod')
    with pytest.raises(FrozenInstanceError):
        backend.project = 'other'  # type: ignore[misc]


def test_without_backend_name_and_base_url_are_still_required() -> None:
    """The generic plugin has no default name or server, as in JS and Go."""
    with pytest.raises(ValueError, match='non-empty string'):
        OpenAICompatible(**cast(Any, {'base_url': 'https://openrouter.ai/api/v1'}))
    with pytest.raises(ValueError, match='needs base_url'):
        OpenAICompatible(**cast(Any, {'name': 'openrouter'}))


@pytest.mark.parametrize(
    ('blocked', 'exc'),
    [
        ('google.auth', ModuleNotFoundError("No module named 'google.auth'", name='google.auth')),
        (
            'google.auth.transport.requests',
            ImportError('The requests library is not installed from please install the requests package'),
        ),
    ],
    ids=['no-google-auth', 'no-requests-transport'],
)
def test_without_google_auth_names_the_extra(blocked: str, exc: ImportError) -> None:
    """A missing google-auth or requests transport fails on the constructor line with the install command."""
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if name == blocked or name.startswith(f'{blocked}.'):
            raise exc
        return real_import(name, *args, **kwargs)

    with (
        patch('builtins.__import__', _blocked_import),
        pytest.raises(ImportError, match=r'genkit-openai\[google-cloud\]'),
    ):
        OpenAICompatible(backend=GoogleCloud(project='p'))


def test_load_adc_refreshes_and_returns_project() -> None:
    """load_adc asks for the cloud-platform scope and refreshes now, so a stale login fails on the first call."""
    credentials = MagicMock(name='user-credentials')
    with patch('google.auth.default', return_value=(credentials, 'gcloud-project')) as default:
        assert load_adc() == (credentials, 'gcloud-project')

    assert default.call_args.kwargs['scopes'] == ['https://www.googleapis.com/auth/cloud-platform']
    credentials.refresh.assert_called_once()


@pytest.mark.parametrize('stale', [False, True], ids=['no-adc', 'stale-login'])
def test_load_adc_failures_name_the_login_command(stale: bool) -> None:
    """A missing or stale login is a setup problem, reported with the command that fixes it."""
    credentials = MagicMock(name='user-credentials')
    if stale:
        credentials.refresh.side_effect = RefreshError('Reauthentication is needed.')
        default = patch('google.auth.default', return_value=(credentials, None))
    else:
        default = patch('google.auth.default', side_effect=DefaultCredentialsError('not found'))

    with default, pytest.raises(GenkitError) as exc_info:
        load_adc()

    assert exc_info.value.status == 'FAILED_PRECONDITION'
    assert 'gcloud auth application-default login' in str(exc_info.value)


def _refresh_caused_by_transport() -> RefreshError:
    err = RefreshError('Metadata server unreachable.')
    err.__cause__ = TransportError('connection reset')
    return err


@pytest.mark.parametrize(
    'failure',
    [
        TransportError('connection reset'),
        RefreshError('Temporary backend error.', retryable=True),
        _refresh_caused_by_transport(),
    ],
    ids=['transport-error', 'retryable-refresh', 'refresh-caused-by-transport'],
)
def test_load_adc_transient_failures_are_unavailable(failure: Exception) -> None:
    """Transient network or metadata-server blips map to UNAVAILABLE so Retry middleware retries them."""
    credentials = MagicMock(name='user-credentials')
    credentials.refresh.side_effect = failure

    with patch('google.auth.default', return_value=(credentials, None)), pytest.raises(GenkitError) as exc_info:
        load_adc()

    assert exc_info.value.status == 'UNAVAILABLE'


@pytest.mark.parametrize(
    'failure',
    [
        TransportError('connection reset'),
        RefreshError('Temporary backend error.', retryable=True),
        _refresh_caused_by_transport(),
    ],
    ids=['transport-error', 'retryable-refresh', 'refresh-caused-by-transport'],
)
@pytest.mark.asyncio
async def test_token_transient_refresh_failures_are_unavailable(failure: Exception) -> None:
    """A transient refresh blip mid-run maps to UNAVAILABLE so Retry middleware can retry."""
    credentials = MagicMock(name='adc-credentials')
    credentials.valid = False
    credentials.refresh.side_effect = failure

    with pytest.raises(GenkitError) as exc_info:
        await AdcToken(credentials)()

    assert exc_info.value.status == 'UNAVAILABLE'


@pytest.mark.asyncio
async def test_token_refreshes_only_when_expired() -> None:
    """The token function refreshes an expired credential and reuses a valid one."""
    credentials = MagicMock(name='adc-credentials')
    credentials.valid = False
    credentials.token = 'fresh'
    token = AdcToken(credentials)

    assert await token() == 'fresh'
    credentials.refresh.assert_called_once()

    credentials.valid = True
    assert await token() == 'fresh'
    credentials.refresh.assert_called_once()


@pytest.mark.asyncio
async def test_token_refresh_rejected_names_the_login_command() -> None:
    """A refresh rejected mid-run fails the call with FAILED_PRECONDITION and the fix."""
    credentials = MagicMock(name='adc-credentials')
    credentials.valid = False
    credentials.refresh.side_effect = RefreshError('Reauthentication is needed.')

    with pytest.raises(GenkitError) as exc_info:
        await AdcToken(credentials)()

    assert exc_info.value.status == 'FAILED_PRECONDITION'
    assert 'gcloud auth application-default login' in str(exc_info.value)


@pytest.mark.asyncio
async def test_explicit_project_beats_the_credentials_project(fake_adc: MagicMock) -> None:
    """GoogleCloud(project=...) wins over the project the credentials carry."""
    fake_adc.return_value = (_credentials(), 'adc-project')
    server = FakeGarden()
    ai = Genkit(plugins=[_garden(server, project='bistro-prod')])

    await ai.generate(model=f'modelgarden/{LLAMA}', prompt='hi')

    assert '/projects/bistro-prod/' in server.requests[-1].url.path


@pytest.mark.asyncio
async def test_base_url_override_does_not_require_project(fake_adc: MagicMock) -> None:
    """With an explicit base_url (e.g. Private Service Connect), no Google Cloud project is needed."""
    fake_adc.return_value = (_credentials(), None)
    server = FakeGarden()
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(server.handler))
    garden = OpenAICompatible(
        backend=GoogleCloud(),
        base_url='https://psc.example.internal/v1',
        client_options={'http_client': http_client},
    )
    ai = Genkit(plugins=[garden])

    res = await ai.generate(model=garden.model(LLAMA), prompt='hi')

    assert res.text == 'Grilled salmon'
    assert str(server.requests[-1].url) == 'https://psc.example.internal/v1/chat/completions'


@pytest.mark.parametrize('bad_url', ['', '   '])
def test_blank_base_url_raises_at_setup(bad_url: str) -> None:
    """An empty or whitespace base_url fails at setup instead of silently falling back to the derived URL."""
    with pytest.raises(ValueError, match='base_url must be a non-empty string'):
        OpenAICompatible(backend=GoogleCloud(project='p'), base_url=bad_url)
    with pytest.raises(ValueError, match='base_url must be a non-empty string'):
        OpenAICompatible(backend=GoogleCloud(project='p'), client_options={'base_url': bad_url})


@pytest.mark.parametrize('header_name', ['Authorization', 'authorization'])
def test_pinned_authorization_header_raises_at_setup(header_name: str) -> None:
    """Pinning Authorization would override Google ADC bearer tokens, so it fails at setup."""
    with pytest.raises(ValueError, match='drop the Authorization header'):
        OpenAICompatible(
            backend=GoogleCloud(project='p'),
            client_options={'default_headers': {header_name: 'Bearer pinned'}},
        )


@pytest.mark.asyncio
async def test_ambient_openai_org_and_project_never_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    """OPENAI_ORG_ID and OPENAI_PROJECT_ID never go out on Google Cloud Model Garden requests."""
    monkeypatch.setenv('OPENAI_ORG_ID', 'org-secret')
    monkeypatch.setenv('OPENAI_PROJECT_ID', 'proj-secret')
    server = FakeGarden()
    ai = Genkit(plugins=[_garden(server, project='p')])

    await ai.generate(model=f'modelgarden/{LLAMA}', prompt='hi')

    headers = server.requests[-1].headers
    assert 'openai-organization' not in headers
    assert 'openai-project' not in headers


@pytest.mark.asyncio
async def test_embed_refuses_secrets_key_before_loading_credentials(fake_adc: MagicMock) -> None:
    """`ai.embed` enforces the same context.secrets refusal as generate."""
    server = FakeGarden()
    ai = Genkit(plugins=[_garden(server, project='p')])

    with pytest.raises(GenkitError) as exc_info:
        await ai.embed(
            embedder='modelgarden/some/embedder',
            content='hello',
            context={'secrets': {'api_key': 'sk-tenant'}},
        )

    assert exc_info.value.status == 'FAILED_PRECONDITION'
    assert 'Google Cloud credentials' in exc_info.value.message
    fake_adc.assert_not_called()
    assert server.requests == []


@pytest.mark.asyncio
async def test_token_serializes_concurrent_refreshes() -> None:
    """Concurrent callers hitting an expired credential refresh once instead of racing."""
    entered = threading.Event()
    release = threading.Event()
    refresh_count = 0

    class _FakeCreds:
        valid = False
        token: str | None = None

        def refresh(self, _request: Any) -> None:  # noqa: ANN401
            nonlocal refresh_count
            refresh_count += 1
            entered.set()
            release.wait(timeout=2)
            self.token = 'refreshed-once'
            self.valid = True

    token = AdcToken(_FakeCreds())
    tasks = [asyncio.create_task(token()) for _ in range(4)]
    await asyncio.to_thread(entered.wait, 2)
    release.set()
    results = await asyncio.gather(*tasks)

    assert results == ['refreshed-once'] * 4
    assert refresh_count == 1


@pytest.mark.parametrize('empty_token', [None, ''])
@pytest.mark.asyncio
async def test_token_guards_empty_or_none_token(empty_token: str | None) -> None:
    """A credential with no usable token fails with FAILED_PRECONDITION instead of leaking None."""
    credentials = MagicMock(name='adc-credentials')
    credentials.valid = True
    credentials.token = empty_token

    with pytest.raises(GenkitError) as exc_info:
        await AdcToken(credentials)()

    assert exc_info.value.status == 'FAILED_PRECONDITION'
    assert 'no Google Cloud access token' in exc_info.value.message


def test_load_adc_maps_refresh_error_from_default() -> None:
    """RefreshError raised directly from google.auth.default() maps like refresh() failures."""
    with (
        patch('google.auth.default', side_effect=RefreshError('Transient metadata error.', retryable=True)),
        pytest.raises(GenkitError) as exc_info,
    ):
        load_adc()
    assert exc_info.value.status == 'UNAVAILABLE'

    with (
        patch('google.auth.default', side_effect=RefreshError('Reauthentication is needed.')),
        pytest.raises(GenkitError) as exc_info,
    ):
        load_adc()
    assert exc_info.value.status == 'FAILED_PRECONDITION'


@pytest.mark.asyncio
async def test_retry_middleware_retries_unavailable_but_not_failed_precondition(fake_adc: MagicMock) -> None:
    """Retry middleware retries transient UNAVAILABLE ADC failures and stops on FAILED_PRECONDITION."""
    fake_adc.side_effect = [GenkitError(status='UNAVAILABLE', message='metadata blip'), (_credentials(), None)]
    server = FakeGarden()
    ai = Genkit(plugins=[_garden(server, project='p')])

    res = await ai.generate(
        model=f'modelgarden/{LLAMA}',
        prompt='hi',
        use=[Retry(max_retries=2, initial_delay_ms=0, no_jitter=True)],
    )
    assert res.text == 'Grilled salmon'
    assert fake_adc.call_count == 2

    fake_adc.reset_mock()
    fake_adc.side_effect = GenkitError(status='FAILED_PRECONDITION', message='not logged in')
    server2 = FakeGarden()
    ai2 = Genkit(plugins=[_garden(server2, project='p')])
    res2 = await ai2.generate(
        model=f'modelgarden/{LLAMA}',
        prompt='hi',
        use=[Retry(max_retries=2, initial_delay_ms=0, no_jitter=True)],
    )
    assert res2.error is not None
    assert res2.error.status == 'FAILED_PRECONDITION'
    assert fake_adc.call_count == 1
