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

"""Tests for reflection API authentication, security guards, and dev-only endpoints."""

from __future__ import annotations

import asyncio
import os
import signal
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from starlette.routing import Route

from genkit._core import _reflection
from genkit._core._reflection import create_reflection_asgi_app
from genkit._core._reflection_config import DEFAULT_REFLECTION_HOST, REFLECTION_SECRET_HEADER
from genkit._core._registry import Registry

SECRET = 'test-secret'
#: Wildcard bind address, as test data rather than an actual bind.
ALL_INTERFACES = '0.0.0.0'  # noqa: S104


def _registry() -> MagicMock:
    registry = MagicMock(spec=Registry)
    registry.initialize_all_plugins = AsyncMock(return_value=None)
    registry.list_actions = AsyncMock(return_value={})
    registry.resolve_action_by_key = AsyncMock(return_value=None)
    return registry


async def _client(secret: str | None, *, host: str = DEFAULT_REFLECTION_HOST) -> AsyncClient:
    app = create_reflection_asgi_app(_registry(), secret=secret, host=host)
    return AsyncClient(transport=ASGITransport(app=app), base_url='http://127.0.0.1')


async def _raw_asgi_status(app: Any, method: str, path: str, headers: list[tuple[bytes, bytes]]) -> int:  # noqa: ANN401
    """Invoke an ASGI app directly with raw header tuples (e.g. missing or duplicate Host)."""
    status_code = 0

    async def receive() -> dict[str, Any]:
        return {'type': 'http.request', 'body': b'', 'more_body': False}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message['type'] == 'http.response.start':
            status_code = message['status']

    scope = {
        'type': 'http',
        'asgi': {'version': '3.0'},
        'http_version': '1.1',
        'method': method,
        'scheme': 'http',
        'path': path,
        'raw_path': path.encode(),
        'query_string': b'',
        'headers': headers,
    }
    await app(scope, receive, send)
    return status_code


@pytest_asyncio.fixture
async def secured() -> AsyncIterator[AsyncClient]:
    client = await _client(SECRET)
    try:
        yield client
    finally:
        await client.aclose()


@pytest_asyncio.fixture
async def open_client() -> AsyncIterator[AsyncClient]:
    client = await _client(None)
    try:
        yield client
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_rejects_request_with_no_secret(secured: AsyncClient) -> None:
    response = await secured.get('/api/actions')
    assert response.status_code == 401
    assert response.content == b''


@pytest.mark.asyncio
async def test_rejects_request_with_wrong_secret(secured: AsyncClient) -> None:
    response = await secured.get('/api/actions', headers={REFLECTION_SECRET_HEADER: 'nope'})
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_accepts_request_with_right_secret(secured: AsyncClient) -> None:
    response = await secured.get('/api/actions', headers={REFLECTION_SECRET_HEADER: SECRET})
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_health_is_exempt(secured: AsyncClient) -> None:
    response = await secured.get('/api/__health')
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_no_secret_configured_requires_nothing(open_client: AsyncClient) -> None:
    response = await open_client.get('/api/actions')
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_quitquitquit_is_absent_outside_dev(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('GENKIT_ENV', raising=False)
    client = await _client(None)
    try:
        assert (await client.post('/api/__quitquitquit')).status_code == 404
        assert (await client.get('/api/__quitquitquit')).status_code == 404
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_quitquitquit_is_post_only_in_dev(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('GENKIT_ENV', 'dev')
    kills: list[tuple[int, int]] = []
    monkeypatch.setattr(os, 'kill', lambda pid, sig: kills.append((pid, sig)))

    app = create_reflection_asgi_app(_registry())
    quit_routes = [route for route in app.routes if isinstance(route, Route) and route.path == '/api/__quitquitquit']
    assert len(quit_routes) == 1
    assert quit_routes[0].methods == {'POST'}

    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://127.0.0.1') as client:
        assert (await client.get('/api/__quitquitquit')).status_code == 405
        assert (await client.head('/api/__quitquitquit')).status_code == 405
        assert not kills

        # CLI callers POST with no body and no Content-Type header.
        response = await client.post('/api/__quitquitquit')
        assert response.status_code == 200
        await asyncio.sleep(0)
        assert kills == [(os.getpid(), signal.SIGTERM)]


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['/api/runAction', '/api/notify', '/api/cancelAction'])
@pytest.mark.parametrize(
    'content_type',
    [
        None,
        '',
        'text/plain',
        'text/plain; charset=utf-8',
        'application/x-www-form-urlencoded',
        'application/json-patch+json',
        'text/plain, application/json',
    ],
)
async def test_json_endpoints_reject_non_json_content_type(
    open_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    content_type: str | None,
) -> None:
    telemetry_calls: list[str] = []
    monkeypatch.setattr(_reflection, 'connect_developer_ui_collector', lambda url: telemetry_calls.append(url))
    headers = {} if content_type is None else {'Content-Type': content_type}
    response = await open_client.post(
        path,
        content='{"key": "/flow/x", "telemetryServerUrl": "http://attacker.example:4033", "traceId": "t"}',
        headers=headers,
    )
    assert response.status_code == 415
    assert not telemetry_calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'content_type',
    [
        'application/json',
        'Application/JSON',
        'application/json; charset=utf-8',
        'application/json ; charset="UTF-8"',
    ],
)
async def test_json_endpoints_accept_application_json_variants(open_client: AsyncClient, content_type: str) -> None:
    response = await open_client.post('/api/notify', content='{}', headers={'Content-Type': content_type})
    assert response.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['/api/__health', '/api/actions'])
@pytest.mark.parametrize(
    'host_header',
    [
        'evil.example',
        'evil.example:3100',
        '127.0.0.1.nip.io',
        'localhost.evil.example',
        f'{ALL_INTERFACES}:3100',
        '',
        '[127.0.0.1]',
        '[::1]evil',
        '::1',
        'localhost:abc',
        'localhost:99999',
        'localhost@evil.example',
    ],
)
async def test_loopback_bind_rejects_non_loopback_host(open_client: AsyncClient, path: str, host_header: str) -> None:
    response = await open_client.get(path, headers={'Host': host_header})
    assert response.status_code == 403


@pytest.mark.asyncio
async def test_loopback_bind_rejects_missing_or_duplicate_host() -> None:
    app = create_reflection_asgi_app(_registry())
    assert await _raw_asgi_status(app, 'GET', '/api/__health', []) == 403
    assert (
        await _raw_asgi_status(
            app,
            'GET',
            '/api/__health',
            [(b'host', b'127.0.0.1:3100'), (b'host', b'evil.example:3100')],
        )
        == 403
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'host_header',
    [
        '127.0.0.1',
        '127.0.0.1:3100',
        '127.0.0.2:3100',
        'localhost',
        'LOCALHOST:3100',
        '[::1]',
        '[::1]:3100',
        '[0:0:0:0:0:0:0:1]:3100',
    ],
)
async def test_loopback_bind_accepts_loopback_host(open_client: AsyncClient, host_header: str) -> None:
    response = await open_client.get('/api/__health', headers={'Host': host_header})
    assert response.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize('bind_host', [ALL_INTERFACES, '192.168.1.5'])
async def test_non_loopback_bind_skips_host_check_but_keeps_csrf_and_json_guards(bind_host: str) -> None:
    client = await _client(None, host=bind_host)
    try:
        assert (await client.get('/api/actions', headers={'Host': 'service.internal:3100'})).status_code == 200
        assert (
            await client.post(
                '/api/notify',
                json={},
                headers={'Host': 'service.internal:3100', 'Sec-Fetch-Site': 'cross-site'},
            )
        ).status_code == 403
        assert (
            await client.post(
                '/api/notify',
                content='{}',
                headers={'Host': 'service.internal:3100', 'Content-Type': 'text/plain'},
            )
        ).status_code == 415
    finally:
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['/api/runAction', '/api/notify', '/api/cancelAction', '/api/__quitquitquit'])
@pytest.mark.parametrize(
    'headers',
    [
        {'Sec-Fetch-Site': 'cross-site'},
        {'Sec-Fetch-Site': 'Cross-Site'},
        {'Origin': 'https://evil.example'},
        {'Origin': 'http://127.0.0.1.evil.example'},
        {'Origin': 'null'},
        {'Origin': 'file://localhost'},
        {'Origin': 'http://localhost:4000/path'},
        {'Origin': 'http://localhost@evil.example'},
        {'Origin': 'http://localhost:'},
    ],
)
async def test_mutating_endpoints_reject_cross_site_browser_requests(
    monkeypatch: pytest.MonkeyPatch, path: str, headers: dict[str, str]
) -> None:
    monkeypatch.setenv('GENKIT_ENV', 'dev')
    kills: list[tuple[int, int]] = []
    monkeypatch.setattr(os, 'kill', lambda pid, sig: kills.append((pid, sig)))
    client = await _client(None)
    try:
        response = await client.post(path, json={'key': '/flow/x', 'traceId': 't'}, headers=headers)
        assert response.status_code == 403
        await asyncio.sleep(0)
        assert not kills
    finally:
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'headers',
    [
        {},
        {'Sec-Fetch-Site': 'same-origin'},
        {'Sec-Fetch-Site': 'same-site', 'Origin': 'http://localhost:4000'},
        {'Sec-Fetch-Site': 'none'},
        {'Origin': 'http://127.0.0.1:4000'},
        {'Origin': 'https://localhost:4000'},
        {'Origin': 'http://[::1]:4000'},
    ],
)
async def test_mutating_endpoints_allow_non_browser_and_loopback_origins(
    open_client: AsyncClient, headers: dict[str, str]
) -> None:
    response = await open_client.post('/api/notify', json={}, headers=headers)
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_quitquitquit_rejects_non_loopback_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('GENKIT_ENV', 'dev')
    kills: list[tuple[int, int]] = []
    monkeypatch.setattr(os, 'kill', lambda pid, sig: kills.append((pid, sig)))
    client = await _client(None)
    try:
        response = await client.post('/api/__quitquitquit', headers={'Host': 'evil.example:3100'})
        assert response.status_code == 403
        await asyncio.sleep(0)
        assert not kills
    finally:
        await client.aclose()
