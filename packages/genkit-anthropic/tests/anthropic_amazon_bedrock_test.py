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

"""Tests for Anthropic(backend=AmazonBedrock(...)): Claude served from Amazon Bedrock Runtime."""

import asyncio
import builtins
import json
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from anthropic import AsyncAnthropicBedrock
from botocore.exceptions import NoCredentialsError, ProfileNotFound
from genkit_anthropic import AmazonBedrock, Anthropic, AnthropicConfig
from genkit_anthropic._amazon_bedrock import load_aws_context

from genkit import FinishReason, Genkit, GenkitError

_AWS_ENV = (
    'AWS_REGION',
    'AWS_DEFAULT_REGION',
    'AWS_PROFILE',
    'AWS_ACCESS_KEY_ID',
    'AWS_SECRET_ACCESS_KEY',
    'AWS_SESSION_TOKEN',
    'AWS_BEARER_TOKEN_BEDROCK',
    'ANTHROPIC_BEDROCK_BASE_URL',
    'ANTHROPIC_API_KEY',
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _AWS_ENV:
        monkeypatch.delenv(name, raising=False)


def _client(plugin: Anthropic) -> Any:  # noqa: ANN401 - the SDK client under test
    async def _get() -> Any:  # noqa: ANN401
        return plugin._backend.client()

    return asyncio.run(_get())


def _bedrock_message_json(text: str = 'Herb-Roasted Chicken') -> dict[str, Any]:
    return {
        'id': 'msg_bedrock_1',
        'type': 'message',
        'role': 'assistant',
        'model': 'claude-sonnet-4-6',
        'content': [{'type': 'text', 'text': text}],
        'stop_reason': 'end_turn',
        'stop_sequence': None,
        'usage': {'input_tokens': 12, 'output_tokens': 6},
    }


def _bedrock_response(text: str = 'Herb-Roasted Chicken') -> Any:  # noqa: ANN401 - stub SDK response
    return SimpleNamespace(
        content=[SimpleNamespace(type='text', text=text)],
        stop_reason='end_turn',
        usage=SimpleNamespace(input_tokens=12, output_tokens=6),
    )


def test_amazon_bedrock_builds_bedrock_client_with_region_and_profile() -> None:
    """The plugin's client is AsyncAnthropicBedrock for the configured region and profile."""
    client = _client(Anthropic(backend=AmazonBedrock(region='us-west-2', profile='bistro-prod')))

    assert isinstance(client, AsyncAnthropicBedrock)
    assert client.aws_region == 'us-west-2'
    assert client.aws_profile == 'bistro-prod'


def test_amazon_bedrock_reads_region_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """AWS_REGION wins over AWS_DEFAULT_REGION; an explicit region beats both."""
    monkeypatch.setenv('AWS_REGION', 'eu-central-1')
    monkeypatch.setenv('AWS_DEFAULT_REGION', 'ap-northeast-1')

    assert _client(Anthropic(backend=AmazonBedrock())).aws_region == 'eu-central-1'
    assert _client(Anthropic(backend=AmazonBedrock(region='us-east-2'))).aws_region == 'us-east-2'


def test_amazon_bedrock_falls_back_to_aws_default_region(monkeypatch: pytest.MonkeyPatch) -> None:
    """AWS_DEFAULT_REGION is used when AWS_REGION is unset."""
    monkeypatch.setenv('AWS_DEFAULT_REGION', 'eu-west-1')

    assert _client(Anthropic(backend=AmazonBedrock())).aws_region == 'eu-west-1'


def test_amazon_bedrock_is_frozen() -> None:
    """AmazonBedrock is a frozen value, so one instance can be shared safely."""
    backend = AmazonBedrock(region='us-east-1')
    with pytest.raises(FrozenInstanceError):
        backend.region = 'us-west-2'  # type: ignore[misc]


def test_amazon_bedrock_rejects_top_level_api_key() -> None:
    """An Anthropic API key can't authenticate Amazon Bedrock, so passing one fails at setup."""
    with pytest.raises(ValueError, match='drop api_key'):
        Anthropic(backend=AmazonBedrock(region='us-east-1'), api_key='sk-ant-test')


def test_amazon_bedrock_validates_client_options_against_bedrock_client() -> None:
    """Bedrock-specific options pass; Vertex/Anthropic-only options name AsyncAnthropicBedrock."""
    plugin = Anthropic(
        backend=AmazonBedrock(region='us-east-1'),
        client_options={'aws_access_key': 'ak', 'aws_secret_key': 'sk', 'max_retries': 1},
    )
    assert _client(plugin).max_retries == 1

    with pytest.raises(TypeError, match='AsyncAnthropicBedrock accepts'):
        Anthropic(backend=AmazonBedrock(region='us-east-1'), client_options={'project_id': 'p'})


@pytest.mark.parametrize('key', ['aws_region', 'aws_profile'])
def test_amazon_bedrock_reserves_region_and_profile(key: str) -> None:
    """AmazonBedrock(region=..., profile=...) owns these, so client_options can't contradict them."""
    with pytest.raises(TypeError, match=f'unexpected client_options key {key!r}'):
        Anthropic(backend=AmazonBedrock(region='us-east-1'), client_options={key: 'other'})


@pytest.mark.parametrize(
    'options',
    [{'aws_access_key': 'ak'}, {'aws_secret_key': 'sk'}],
    ids=['access-only', 'secret-only'],
)
def test_amazon_bedrock_rejects_partial_static_keys(options: dict[str, Any]) -> None:
    """Passing only half of an AWS key pair fails at setup."""
    with pytest.raises(ValueError, match='both aws_access_key and aws_secret_key'):
        Anthropic(backend=AmazonBedrock(region='us-east-1'), client_options=options)


def test_amazon_bedrock_rejects_bearer_token_with_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Bedrock bearer token cannot be combined with an AWS profile or static credentials."""
    with pytest.raises(ValueError, match='cannot combine a Bedrock bearer token'):
        Anthropic(backend=AmazonBedrock(region='us-east-1', profile='prod'), client_options={'api_key': 'tok'})

    monkeypatch.setenv('AWS_BEARER_TOKEN_BEDROCK', 'env-tok')
    with pytest.raises(ValueError, match='cannot combine a Bedrock bearer token'):
        Anthropic(backend=AmazonBedrock(region='us-east-1', profile='prod'))


def test_amazon_bedrock_accepts_base_url() -> None:
    """base_url overrides the Bedrock Runtime endpoint (e.g. a VPC PrivateLink endpoint)."""
    client = _client(
        Anthropic(
            backend=AmazonBedrock(region='us-east-1'),
            base_url='https://vpce-123.bedrock-runtime.us-east-1.vpce.amazonaws.com',
        )
    )
    assert str(client.base_url).rstrip('/') == 'https://vpce-123.bedrock-runtime.us-east-1.vpce.amazonaws.com'


def test_amazon_bedrock_without_extra_names_install_command(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing boto3 fails at setup with the uv add command for the extra."""
    real_import = builtins.__import__

    def _missing_boto3(name: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if name == 'boto3' or name.startswith('boto3.'):
            raise ModuleNotFoundError("No module named 'boto3'", name='boto3')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', _missing_boto3)

    with pytest.raises(ImportError, match=r'genkit-anthropic\[amazon-bedrock\]'):
        Anthropic(backend=AmazonBedrock(region='us-east-1'))


def test_load_aws_context_fails_loudly_without_region() -> None:
    """Unlike AsyncAnthropicBedrock, missing region fails instead of silently routing to us-east-1."""
    session = MagicMock()
    session.region_name = None
    with patch('boto3.Session', return_value=session), pytest.raises(GenkitError) as exc_info:
        load_aws_context(AmazonBedrock(), check_credentials=True)

    assert exc_info.value.status == 'FAILED_PRECONDITION'
    assert 'AmazonBedrock(region=...)' in str(exc_info.value)
    assert 'AWS_REGION' in str(exc_info.value)


def test_load_aws_context_reads_region_from_profile() -> None:
    """When no arg or env var is set, region comes from ~/.aws/config via the boto3 session."""
    session = MagicMock()
    session.region_name = 'eu-west-2'
    creds = MagicMock()
    session.get_credentials.return_value = creds

    with patch('boto3.Session', return_value=session) as session_cls:
        assert load_aws_context(AmazonBedrock(profile='kitchen'), check_credentials=True) == 'eu-west-2'

    session_cls.assert_called_once_with(profile_name='kitchen')
    creds.get_frozen_credentials.assert_called_once()


def test_load_aws_context_missing_profile_fails_precondition() -> None:
    """An unknown AWS profile fails as FAILED_PRECONDITION naming the profile."""
    with (
        patch('boto3.Session', side_effect=ProfileNotFound(profile='ghost')),
        pytest.raises(GenkitError) as exc_info,
    ):
        load_aws_context(AmazonBedrock(region='us-east-1', profile='ghost'), check_credentials=True)

    assert exc_info.value.status == 'FAILED_PRECONDITION'
    assert "'ghost'" in str(exc_info.value)


def test_load_aws_context_missing_or_broken_credentials_fails_precondition() -> None:
    """Missing or unreadable AWS credentials become FAILED_PRECONDITION rather than a raw RuntimeError."""
    session = MagicMock()
    session.region_name = 'us-east-1'
    session.get_credentials.return_value = None

    with patch('boto3.Session', return_value=session), pytest.raises(GenkitError) as exc_info:
        load_aws_context(AmazonBedrock(region='us-east-1'), check_credentials=True)
    assert exc_info.value.status == 'FAILED_PRECONDITION'
    assert 'found no AWS credentials' in str(exc_info.value)

    creds = MagicMock()
    creds.get_frozen_credentials.side_effect = NoCredentialsError()
    session.get_credentials.return_value = creds
    with patch('boto3.Session', return_value=session), pytest.raises(GenkitError) as exc_info:
        load_aws_context(AmazonBedrock(region='us-east-1'), check_credentials=True)
    assert exc_info.value.status == 'FAILED_PRECONDITION'
    assert 'could not resolve AWS credentials' in str(exc_info.value)


@pytest.mark.asyncio
async def test_amazon_bedrock_prepare_retries_after_failure_and_caches_success() -> None:
    """A failed AWS lookup is not cached; once credentials appear, preparation runs once."""
    plugin = Anthropic(backend=AmazonBedrock(region='us-east-1'))
    with patch(
        'genkit_anthropic._amazon_bedrock.load_aws_context',
        side_effect=[GenkitError(status='FAILED_PRECONDITION', message='no creds'), 'us-east-1'],
    ) as load_ctx:
        with pytest.raises(GenkitError):
            await plugin._backend.request_client(None)
        first = await plugin._backend.request_client(None)
        second = await plugin._backend.request_client(None)

    assert first is second
    assert load_ctx.call_count == 2


@pytest.mark.asyncio
async def test_amazon_bedrock_bearer_token_skips_sigv4_credential_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """AWS_BEARER_TOKEN_BEDROCK authenticates without probing boto3 credentials."""
    monkeypatch.setenv('AWS_BEARER_TOKEN_BEDROCK', 'bedrock-token')
    plugin = Anthropic(backend=AmazonBedrock(region='us-east-1'))
    with patch('boto3.Session') as session_cls:
        client = await plugin._backend.request_client(None)

    assert isinstance(client, AsyncAnthropicBedrock)
    assert client.api_key == 'bedrock-token'
    session_cls.assert_not_called()


@pytest.mark.asyncio
async def test_amazon_bedrock_rejects_secrets_key_before_probing_aws() -> None:
    """A context.secrets key cannot bill an AWS account and fails before touching AWS."""
    plugin = Anthropic(backend=AmazonBedrock())
    ai = Genkit(plugins=[plugin])
    with (
        patch('genkit_anthropic._amazon_bedrock.load_aws_context') as load_ctx,
        patch('anthropic.resources.messages.AsyncMessages.create', AsyncMock()) as create,
    ):
        response = await ai.generate(
            model=Anthropic.claude('global.anthropic.claude-sonnet-4-6'),
            prompt='Suggest a dish.',
            context={'secrets': {'api_key': 'tenant-secret-key'}},
        )

    assert response.finish_reason == FinishReason.FAILED
    assert response.error is not None
    assert response.error.status == 'FAILED_PRECONDITION'
    assert 'AWS credentials' in response.error.message
    assert 'tenant-secret-key' not in response.error.message
    load_ctx.assert_not_called()
    create.assert_not_called()


@pytest.mark.asyncio
async def test_amazon_bedrock_list_actions_does_not_advertise_bare_anthropic_ids() -> None:
    """Bedrock Runtime rejects bare Anthropic names like claude-sonnet-5-5, so list_actions stays empty."""
    plugin = Anthropic(backend=AmazonBedrock(region='us-east-1'))
    assert await plugin.list_actions() == []


@pytest.mark.asyncio
async def test_amazon_bedrock_generate_sends_bedrock_invoke_request() -> None:
    """End-to-end generate hits Bedrock Runtime /model/<id>/invoke with AnthropicConfig fields."""
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append({
            'url': str(request.url),
            'auth': request.headers.get('authorization'),
            'body': json.loads(request.content.decode()),
        })
        return httpx.Response(200, json=_bedrock_message_json('Grilled Sea Bass'))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        ai = Genkit(
            plugins=[
                Anthropic(
                    backend=AmazonBedrock(region='us-west-2'),
                    client_options={'api_key': 'test-bedrock-token', 'http_client': http_client},
                )
            ]
        )
        res = await ai.generate(
            model=Anthropic.claude('global.anthropic.claude-sonnet-4-6'),
            prompt='Suggest a fish dish.',
            config=AnthropicConfig(thinking='adaptive', effort='medium'),
        )

    assert res.text == 'Grilled Sea Bass'
    assert len(captured) == 1
    assert captured[0]['url'] == (
        'https://bedrock-runtime.us-west-2.amazonaws.com/model/global.anthropic.claude-sonnet-4-6/invoke'
    )
    assert captured[0]['auth'] == 'Bearer test-bedrock-token'
    assert captured[0]['body']['anthropic_version'] == 'bedrock-2023-05-31'
    assert captured[0]['body']['thinking'] == {'type': 'adaptive'}
    assert captured[0]['body']['output_config'] == {'effort': 'medium'}


@pytest.mark.asyncio
async def test_amazon_bedrock_beta_generate_sends_only_field_required_betas() -> None:
    """Anthropic API default betas stay off Bedrock; task_budget still brings its header."""
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, json=_bedrock_message_json('Done'))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        ai = Genkit(
            plugins=[
                Anthropic(
                    backend=AmazonBedrock(region='us-east-1'),
                    client_options={'api_key': 'test-bedrock-token', 'http_client': http_client},
                )
            ]
        )
        await ai.generate(
            model=Anthropic.claude('global.anthropic.claude-sonnet-4-6'),
            prompt='Suggest a dish.',
            config={'apiVersion': 'beta'},
        )
        await ai.generate(
            model=Anthropic.claude('global.anthropic.claude-sonnet-4-6'),
            prompt='Suggest a dish.',
            config={'taskBudget': 20000},
        )

    assert 'anthropic_beta' not in captured[0]
    assert captured[1]['anthropic_beta'] == ['task-budgets-2026-03-13']


@pytest.mark.asyncio
async def test_amazon_bedrock_beta_streaming_falls_back_to_messages_stream_with_header() -> None:
    """AsyncAnthropicBedrock.beta.messages lacks .stream(); beta streaming routes via messages.stream."""
    plugin = Anthropic(
        backend=AmazonBedrock(region='us-east-1'),
        client_options={'api_key': 'test-bedrock-token'},
    )
    ai = Genkit(plugins=[plugin])
    client = await plugin._backend.request_client(None)
    assert not hasattr(client.beta.messages, 'stream')

    class _FakeStream:
        async def __aenter__(self) -> '_FakeStream':
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def __aiter__(self) -> '_FakeStream':
            self._events = iter([
                SimpleNamespace(type='content_block_delta', delta=SimpleNamespace(type='text_delta', text='Ok'))
            ])
            return self

        async def __anext__(self) -> Any:  # noqa: ANN401
            try:
                return next(self._events)
            except StopIteration as e:
                raise StopAsyncIteration from e

        async def get_final_message(self) -> Any:  # noqa: ANN401
            return _bedrock_response('Ok')

    with patch.object(client.messages, 'stream', return_value=_FakeStream()) as stream_mock:
        stream_response = ai.generate_stream(
            model=Anthropic.claude('global.anthropic.claude-sonnet-4-6'),
            prompt='Suggest a dish.',
            config={'taskBudget': 20000},
        )
        chunks = [chunk.text async for chunk in stream_response.stream]
        final = await stream_response.response

    assert chunks == ['Ok']
    assert final.text == 'Ok'
    stream_mock.assert_called_once()
    assert 'betas' not in stream_mock.call_args.kwargs
    assert stream_mock.call_args.kwargs['extra_headers'] == {'anthropic-beta': 'task-budgets-2026-03-13'}
