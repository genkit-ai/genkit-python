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

"""Tests for shared GoogleCloud config and ADC helpers in genkit core."""

import builtins
import sys
import types
from dataclasses import FrozenInstanceError
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import genkit
import genkit.plugin_api
from genkit import GenkitError, GoogleCloud
from genkit.plugin_api import (
    GoogleAdcToken,
    load_google_adc,
    require_google_auth,
    resolve_google_cloud_location,
    resolve_google_cloud_project,
)

_ENV = ('GCLOUD_PROJECT', 'GOOGLE_CLOUD_PROJECT', 'GOOGLE_CLOUD_LOCATION')


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)


class _FakeDefaultCredentialsError(Exception):
    pass


class _FakeRefreshError(Exception):
    pass


@pytest.fixture
def fake_google_auth(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Install a lightweight fake google.auth hierarchy so tests don't depend on google-auth."""
    google_mod = types.ModuleType('google')
    auth_mod = types.ModuleType('google.auth')
    exceptions_mod = types.ModuleType('google.auth.exceptions')
    transport_mod = types.ModuleType('google.auth.transport')
    requests_mod = types.ModuleType('google.auth.transport.requests')

    default_mock = MagicMock(name='google.auth.default')
    auth_mod.default = default_mock  # type: ignore[attr-defined]
    exceptions_mod.DefaultCredentialsError = _FakeDefaultCredentialsError  # type: ignore[attr-defined]
    exceptions_mod.RefreshError = _FakeRefreshError  # type: ignore[attr-defined]
    requests_mod.Request = MagicMock(name='google.auth.transport.requests.Request')  # type: ignore[attr-defined]

    google_mod.auth = auth_mod  # type: ignore[attr-defined]
    auth_mod.exceptions = exceptions_mod  # type: ignore[attr-defined]
    auth_mod.transport = transport_mod  # type: ignore[attr-defined]
    transport_mod.requests = requests_mod  # type: ignore[attr-defined]

    for mod_name, mod in [
        ('google', google_mod),
        ('google.auth', auth_mod),
        ('google.auth.exceptions', exceptions_mod),
        ('google.auth.transport', transport_mod),
        ('google.auth.transport.requests', requests_mod),
    ]:
        monkeypatch.setitem(sys.modules, mod_name, mod)
    return default_mock


def test_google_cloud_export_boundary() -> None:
    """GoogleCloud is exported at top-level genkit; plugin ADC helpers live in genkit.plugin_api."""
    assert 'GoogleCloud' in genkit.__all__
    assert 'GoogleCloud' not in genkit.plugin_api.__all__
    for helper in (
        'GoogleAdcToken',
        'load_google_adc',
        'require_google_auth',
        'resolve_google_cloud_location',
        'resolve_google_cloud_project',
    ):
        assert helper in genkit.plugin_api.__all__
        assert helper not in genkit.__all__


def test_google_cloud_is_frozen_and_keyword_only() -> None:
    """GoogleCloud rejects positional args and mutation."""
    cfg = GoogleCloud(project='bistro-prod', location='us-central1')

    assert cfg.project == 'bistro-prod'
    assert cfg.location == 'us-central1'
    with pytest.raises(FrozenInstanceError):
        cfg.project = 'other'  # type: ignore[misc]
    with pytest.raises(TypeError):
        GoogleCloud('bistro-prod')  # type: ignore[misc]


def test_resolve_google_cloud_project_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    """project= wins over GCLOUD_PROJECT, which wins over GOOGLE_CLOUD_PROJECT, else None."""
    assert resolve_google_cloud_project(GoogleCloud()) is None

    monkeypatch.setenv('GOOGLE_CLOUD_PROJECT', 'from-google-cloud')
    assert resolve_google_cloud_project(GoogleCloud()) == 'from-google-cloud'

    monkeypatch.setenv('GCLOUD_PROJECT', 'from-gcloud')
    assert resolve_google_cloud_project(GoogleCloud()) == 'from-gcloud'

    assert resolve_google_cloud_project(GoogleCloud(project='explicit')) == 'explicit'


def test_resolve_google_cloud_location_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    """location= wins over GOOGLE_CLOUD_LOCATION, which wins over the plugin's default."""
    assert resolve_google_cloud_location(GoogleCloud(), default='us-central1') == 'us-central1'
    assert resolve_google_cloud_location(GoogleCloud(), default='global') == 'global'

    monkeypatch.setenv('GOOGLE_CLOUD_LOCATION', 'europe-west4')
    assert resolve_google_cloud_location(GoogleCloud(), default='us-central1') == 'europe-west4'

    assert resolve_google_cloud_location(GoogleCloud(location='us-east5'), default='us-central1') == 'us-east5'


def test_require_google_auth_names_caller_and_extra() -> None:
    """Missing google-auth raises ImportError naming the plugin caller and uv add command."""
    real_import = builtins.__import__

    def _no_google_auth(name: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if name == 'google.auth' or name.startswith('google.auth.'):
            raise ModuleNotFoundError(name=name)
        return real_import(name, *args, **kwargs)

    with (
        patch('builtins.__import__', _no_google_auth),
        pytest.raises(
            ImportError,
            match=(
                r'DemoPlugin\(backend=GoogleCloud\(\)\) needs the google-cloud extra: '
                r"uv add 'genkit-demo\[google-cloud\]'"
            ),
        ),
    ):
        require_google_auth(caller='DemoPlugin(backend=GoogleCloud())', extra='genkit-demo[google-cloud]')


def test_load_google_adc_refreshes_and_returns_project(fake_google_auth: MagicMock) -> None:
    """load_google_adc requests cloud-platform scope and refreshes immediately."""
    credentials = MagicMock(name='user-credentials')
    fake_google_auth.return_value = (credentials, 'gcloud-project')

    assert load_google_adc(caller='DemoPlugin(backend=GoogleCloud())') == (credentials, 'gcloud-project')
    assert fake_google_auth.call_args.kwargs['scopes'] == ['https://www.googleapis.com/auth/cloud-platform']
    credentials.refresh.assert_called_once()


@pytest.mark.parametrize('stale', [False, True], ids=['no-adc', 'stale-login'])
def test_load_google_adc_failures_map_to_failed_precondition(fake_google_auth: MagicMock, stale: bool) -> None:
    """Missing or stale credentials raise FAILED_PRECONDITION naming caller and the gcloud fix."""
    credentials = MagicMock(name='user-credentials')
    if stale:
        cause: Exception = _FakeRefreshError('Reauthentication is needed.')
        credentials.refresh.side_effect = cause
        fake_google_auth.return_value = (credentials, None)
    else:
        cause = _FakeDefaultCredentialsError('not found')
        fake_google_auth.side_effect = cause

    with pytest.raises(GenkitError) as exc_info:
        load_google_adc(caller='DemoPlugin(backend=GoogleCloud())')

    assert exc_info.value.status == 'FAILED_PRECONDITION'
    assert 'DemoPlugin(backend=GoogleCloud())' in exc_info.value.message
    assert 'gcloud auth application-default login' in exc_info.value.message
    assert exc_info.value.__cause__ is cause


@pytest.mark.asyncio
async def test_google_adc_token_refreshes_only_when_expired(fake_google_auth: MagicMock) -> None:
    """GoogleAdcToken refreshes expired credentials and reuses valid ones."""
    del fake_google_auth
    credentials = MagicMock(name='adc-credentials')
    credentials.valid = False
    credentials.token = 'fresh'
    token = GoogleAdcToken(credentials, caller='DemoPlugin(backend=GoogleCloud())')

    assert await token() == 'fresh'
    credentials.refresh.assert_called_once()

    credentials.valid = True
    assert await token() == 'fresh'
    credentials.refresh.assert_called_once()


@pytest.mark.asyncio
async def test_google_adc_token_refresh_failure_maps_to_failed_precondition(fake_google_auth: MagicMock) -> None:
    """A rejected mid-run refresh raises FAILED_PRECONDITION naming caller and the gcloud fix."""
    del fake_google_auth
    cause = _FakeRefreshError('Reauthentication is needed.')
    credentials = MagicMock(name='adc-credentials')
    credentials.valid = False
    credentials.refresh.side_effect = cause

    with pytest.raises(GenkitError) as exc_info:
        await GoogleAdcToken(credentials, caller='DemoPlugin(backend=GoogleCloud())')()

    assert exc_info.value.status == 'FAILED_PRECONDITION'
    assert 'DemoPlugin(backend=GoogleCloud())' in exc_info.value.message
    assert 'gcloud auth application-default login' in exc_info.value.message
    assert exc_info.value.__cause__ is cause
