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

"""OpenAICompatible(backend=AmazonBedrock()): Bedrock's OpenAI-compatible models, against a fake endpoint."""

import builtins
import json
from dataclasses import FrozenInstanceError
from typing import Any, cast
from unittest.mock import MagicMock, patch

import httpx
import pytest
from botocore.credentials import Credentials
from botocore.exceptions import NoCredentialsError, ProfileNotFound
from genkit_openai import AmazonBedrock, OpenAI, OpenAICompatible
from genkit_openai._amazon_bedrock import bedrock_base_url, load_aws_context

from genkit import FinishReason, Genkit, GenkitError

MODEL_ID = 'openai.gpt-oss-20b-1:0'
_AWS_ENV = (
    'AWS_REGION',
    'AWS_DEFAULT_REGION',
    'AWS_PROFILE',
    'AWS_ACCESS_KEY_ID',
    'AWS_SECRET_ACCESS_KEY',
    'AWS_SESSION_TOKEN',
    'AWS_BEARER_TOKEN_BEDROCK',
    'OPENAI_API_KEY',
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _AWS_ENV:
        monkeypatch.delenv(name, raising=False)


class FakeBedrock:
    """Answers OpenAI chat completions like Bedrock Runtime's /openai/v1 endpoint, recording requests."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                'id': 'chatcmpl-bedrock-1',
                'object': 'chat.completion',
                'created': 0,
                'model': body['model'],
                'choices': [
                    {'index': 0, 'message': {'role': 'assistant', 'content': 'Grilled salmon'}, 'finish_reason': 'stop'}
                ],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
            },
        )


def _fake_credentials() -> Credentials:
    return Credentials('AKIAEXAMPLE', 'SECRETEXAMPLE', 'SESSIONTOKEN')


def _bedrock(
    server: FakeBedrock,
    *,
    name: str | None = None,
    base_url: str | None = None,
    **config: Any,  # noqa: ANN401
) -> OpenAICompatible:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(server.handler))
    return OpenAICompatible(
        name=name,
        base_url=base_url,
        backend=AmazonBedrock(**config),
        client_options={'http_client': http_client},
    )


@pytest.mark.asyncio
async def test_generate_signs_request_with_sigv4_for_bedrock_runtime() -> None:
    """Default auth signs outgoing requests to bedrock-runtime.<region>.amazonaws.com/openai/v1 with SigV4."""
    server = FakeBedrock()
    bedrock = _bedrock(server, region='us-west-2')
    ai = Genkit(plugins=[bedrock])

    with patch('genkit_openai._amazon_bedrock.load_aws_context', return_value=('us-west-2', _fake_credentials())):
        response = await ai.generate(model=bedrock.model(MODEL_ID), prompt='Suggest a dish.')

    assert response.text == 'Grilled salmon'
    request = server.requests[-1]
    assert str(request.url) == 'https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/chat/completions'
    auth_header = request.headers['authorization']
    assert auth_header.startswith('AWS4-HMAC-SHA256 ')
    assert '/us-west-2/bedrock/aws4_request' in auth_header
    assert 'x-amz-date' in request.headers
    assert request.headers['x-amz-security-token'] == 'SESSIONTOKEN'
    assert json.loads(request.content)['model'] == MODEL_ID


@pytest.mark.asyncio
async def test_mantle_base_url_signs_with_bedrock_mantle_service_name() -> None:
    """Overriding base_url to a Bedrock Mantle host signs requests for the bedrock-mantle SigV4 service."""
    server = FakeBedrock()
    bedrock = _bedrock(server, region='us-east-2', base_url='https://bedrock-mantle.us-east-2.api.aws/v1')
    ai = Genkit(plugins=[bedrock])

    with patch('genkit_openai._amazon_bedrock.load_aws_context', return_value=('us-east-2', _fake_credentials())):
        await ai.generate(model=bedrock.model(MODEL_ID), prompt='hi')

    request = server.requests[-1]
    assert str(request.url) == 'https://bedrock-mantle.us-east-2.api.aws/v1/chat/completions'
    assert '/us-east-2/bedrock-mantle/aws4_request' in request.headers['authorization']


@pytest.mark.asyncio
async def test_bearer_token_authenticates_without_sigv4(monkeypatch: pytest.MonkeyPatch) -> None:
    """AWS_BEARER_TOKEN_BEDROCK sends a Bearer token and skips boto3 credential lookup."""
    monkeypatch.setenv('AWS_BEARER_TOKEN_BEDROCK', 'bedrock-bearer-tok')
    server = FakeBedrock()
    bedrock = _bedrock(server, region='us-east-1')
    ai = Genkit(plugins=[bedrock])

    with patch('boto3.Session') as session_cls:
        response = await ai.generate(model=bedrock.model(MODEL_ID), prompt='hi')

    assert response.text == 'Grilled salmon'
    assert server.requests[-1].headers['authorization'] == 'Bearer bedrock-bearer-tok'
    session_cls.assert_not_called()


def test_bedrock_base_url_format() -> None:
    """Bedrock Runtime's OpenAI-compatible URL uses the regional bedrock-runtime host."""
    assert bedrock_base_url(region='eu-central-1') == 'https://bedrock-runtime.eu-central-1.amazonaws.com/openai/v1'


def test_amazon_bedrock_is_frozen() -> None:
    """AmazonBedrock is a frozen value, so one instance can be shared safely."""
    backend = AmazonBedrock(region='us-east-1')
    with pytest.raises(FrozenInstanceError):
        backend.region = 'us-west-2'  # type: ignore[misc]


@pytest.mark.parametrize(
    ('name', 'expected'),
    [(None, 'bedrock'), ('bedrock', 'bedrock'), ('bedrock-eu', 'bedrock-eu')],
)
def test_name_defaults_to_bedrock_and_accepts_custom_names(name: str | None, expected: str) -> None:
    """With AmazonBedrock the namespace defaults to bedrock, and any valid single-segment name is allowed."""
    plugin = OpenAICompatible(backend=AmazonBedrock(region='us-east-1'), name=name)

    assert plugin.name == expected
    assert plugin.model(MODEL_ID).name == f'{expected}/{MODEL_ID}'


@pytest.mark.asyncio
async def test_custom_names_allow_multiple_regions_and_openai_side_by_side(monkeypatch: pytest.MonkeyPatch) -> None:
    """Custom names let multiple AWS regions coexist with OpenAI() in one Genkit instance."""
    monkeypatch.setenv('AWS_BEARER_TOKEN_BEDROCK', 'tok')
    us_server, eu_server = FakeBedrock(), FakeBedrock()
    us = _bedrock(us_server, name='bedrock-us', region='us-west-2')
    eu = _bedrock(eu_server, name='bedrock-eu', region='eu-central-1')
    ai = Genkit(plugins=[OpenAI(api_key='sk-openai'), us, eu])

    await ai.generate(model=us.model(MODEL_ID), prompt='hi')
    await ai.generate(model=eu.model(MODEL_ID), prompt='hi')

    assert str(us_server.requests[-1].url).startswith('https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/')
    assert str(eu_server.requests[-1].url).startswith('https://bedrock-runtime.eu-central-1.amazonaws.com/openai/v1/')
    assert await ai.lookup_model('openai/gpt-4o') is not None


@pytest.mark.parametrize('bad_name', ['', 'bedrock/eu'])
def test_invalid_name_with_amazon_bedrock_raises(bad_name: str) -> None:
    """Custom names still enforce the single-segment namespace rule."""
    with pytest.raises(ValueError, match='non-empty string without'):
        OpenAICompatible(backend=AmazonBedrock(region='us-east-1'), name=bad_name)


def test_setup_validation_rejects_api_key_reserved_options_and_conflicts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid auth combinations and reserved/duplicate options fail on the constructor line."""
    with pytest.raises(ValueError, match='drop api_key'):
        OpenAICompatible(backend=AmazonBedrock(region='us-east-1'), **cast(Any, {'api_key': 'sk-x'}))

    with pytest.raises(TypeError, match="unexpected client_options key 'api_key'"):
        OpenAICompatible(backend=AmazonBedrock(region='us-east-1'), client_options={'api_key': 'sk-x'})

    with pytest.raises(TypeError, match='base_url both as an argument and in client_options'):
        OpenAICompatible(
            backend=AmazonBedrock(region='us-east-1'),
            base_url='https://a.example.internal/v1',
            client_options={'base_url': 'https://b.example.internal/v1'},
        )

    monkeypatch.setenv('AWS_BEARER_TOKEN_BEDROCK', 'tok')
    with pytest.raises(ValueError, match='cannot combine AWS_BEARER_TOKEN_BEDROCK with profile='):
        OpenAICompatible(backend=AmazonBedrock(region='us-east-1', profile='prod'))


@pytest.mark.asyncio
async def test_client_options_base_url_overrides_endpoint_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """base_url supplied via client_options overrides the derived URL without colliding on AsyncOpenAI."""
    monkeypatch.setenv('AWS_BEARER_TOKEN_BEDROCK', 'tok')
    server = FakeBedrock()
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(server.handler))
    bedrock = OpenAICompatible(
        backend=AmazonBedrock(region='us-east-1'),
        client_options={'base_url': 'https://vpce.example.internal/openai/v1', 'http_client': http_client},
    )
    ai = Genkit(plugins=[bedrock])

    await ai.generate(model=bedrock.model(MODEL_ID), prompt='hi')

    assert str(server.requests[-1].url) == 'https://vpce.example.internal/openai/v1/chat/completions'


def test_without_boto3_names_the_extra() -> None:
    """Missing boto3 fails on the constructor line with the uv add command for the extra."""
    real_import = builtins.__import__

    def _no_boto3(name: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if name == 'boto3' or name.startswith('boto3.'):
            raise ModuleNotFoundError(name=name)
        return real_import(name, *args, **kwargs)

    with (
        patch('builtins.__import__', _no_boto3),
        pytest.raises(ImportError, match=r'genkit-openai\[amazon-bedrock\]'),
    ):
        OpenAICompatible(backend=AmazonBedrock(region='us-east-1'))


def test_load_aws_context_region_precedence_and_no_silent_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Region resolves from arg -> AWS_REGION -> AWS_DEFAULT_REGION -> profile, and fails if unset."""
    session = MagicMock()
    session.region_name = None
    with patch('boto3.Session', return_value=session), pytest.raises(GenkitError) as exc_info:
        load_aws_context(AmazonBedrock(), need_credentials=True)
    assert exc_info.value.status == 'FAILED_PRECONDITION'
    assert 'AmazonBedrock(region=...)' in str(exc_info.value)

    session.region_name = 'eu-west-2'
    creds = MagicMock()
    session.get_credentials.return_value = creds
    with patch('boto3.Session', return_value=session) as session_cls:
        region, resolved_creds = load_aws_context(AmazonBedrock(profile='kitchen'), need_credentials=True)
    assert region == 'eu-west-2'
    assert resolved_creds is creds
    session_cls.assert_called_once_with(profile_name='kitchen')

    monkeypatch.setenv('AWS_DEFAULT_REGION', 'ap-northeast-1')
    assert load_aws_context(AmazonBedrock(), need_credentials=False) == ('ap-northeast-1', None)
    monkeypatch.setenv('AWS_REGION', 'us-east-2')
    assert load_aws_context(AmazonBedrock(), need_credentials=False) == ('us-east-2', None)
    assert load_aws_context(AmazonBedrock(region='us-west-2'), need_credentials=False) == ('us-west-2', None)


def test_load_aws_context_missing_profile_or_credentials_fails_precondition() -> None:
    """Missing profile, missing credentials, and botocore credential errors map to FAILED_PRECONDITION."""
    with patch('boto3.Session', side_effect=ProfileNotFound(profile='ghost')), pytest.raises(GenkitError) as exc_info:
        load_aws_context(AmazonBedrock(region='us-east-1', profile='ghost'), need_credentials=True)
    assert exc_info.value.status == 'FAILED_PRECONDITION'
    assert "'ghost'" in str(exc_info.value)

    session = MagicMock()
    session.region_name = 'us-east-1'
    session.get_credentials.return_value = None
    with patch('boto3.Session', return_value=session), pytest.raises(GenkitError) as exc_info:
        load_aws_context(AmazonBedrock(region='us-east-1'), need_credentials=True)
    assert exc_info.value.status == 'FAILED_PRECONDITION'
    assert 'found no AWS credentials' in str(exc_info.value)

    creds = MagicMock()
    creds.get_frozen_credentials.side_effect = NoCredentialsError()
    session.get_credentials.return_value = creds
    with patch('boto3.Session', return_value=session), pytest.raises(GenkitError) as exc_info:
        load_aws_context(AmazonBedrock(region='us-east-1'), need_credentials=True)
    assert exc_info.value.status == 'FAILED_PRECONDITION'
    assert 'could not resolve AWS credentials' in str(exc_info.value)


@pytest.mark.asyncio
async def test_failed_prepare_is_not_cached_and_retries_after_login() -> None:
    """A failed AWS lookup isn't cached; once credentials resolve, preparation runs once."""
    server = FakeBedrock()
    ai = Genkit(plugins=[_bedrock(server, region='us-east-1')])
    with patch(
        'genkit_openai._amazon_bedrock.load_aws_context',
        side_effect=[
            GenkitError(status='FAILED_PRECONDITION', message='no creds'),
            ('us-east-1', _fake_credentials()),
        ],
    ) as load_ctx:
        first = await ai.generate(model=f'bedrock/{MODEL_ID}', prompt='hi')
        second = await ai.generate(model=f'bedrock/{MODEL_ID}', prompt='hi')
        third = await ai.generate(model=f'bedrock/{MODEL_ID}', prompt='hi')

    assert first.error is not None and first.error.status == 'FAILED_PRECONDITION'
    assert second.text == 'Grilled salmon'
    assert third.text == 'Grilled salmon'
    assert load_ctx.call_count == 2


@pytest.mark.asyncio
async def test_mid_run_expired_credentials_map_to_failed_precondition() -> None:
    """If refreshable AWS credentials fail mid-run during SigV4 signing, the error is FAILED_PRECONDITION."""
    server = FakeBedrock()
    ai = Genkit(plugins=[_bedrock(server, region='us-east-1')])
    creds = MagicMock()
    creds.get_frozen_credentials.side_effect = NoCredentialsError()

    with patch('genkit_openai._amazon_bedrock.load_aws_context', return_value=('us-east-1', creds)):
        response = await ai.generate(model=f'bedrock/{MODEL_ID}', prompt='hi')

    assert response.finish_reason == FinishReason.FAILED
    assert response.error is not None
    assert response.error.status == 'FAILED_PRECONDITION'
    assert 'could not refresh AWS credentials' in response.error.message
    assert server.requests == []


@pytest.mark.asyncio
async def test_secrets_key_refused_before_probing_aws() -> None:
    """A context.secrets key cannot bill an AWS account and fails before touching AWS."""
    server = FakeBedrock()
    ai = Genkit(plugins=[_bedrock(server, region='us-east-1')])

    with patch('genkit_openai._amazon_bedrock.load_aws_context') as load_ctx:
        response = await ai.generate(
            model=f'bedrock/{MODEL_ID}',
            prompt='hi',
            context={'secrets': {'api_key': 'sk-tenant-secret'}},
        )

    assert response.error is not None
    assert response.error.status == 'FAILED_PRECONDITION'
    assert 'AWS credentials' in response.error.message
    assert 'sk-tenant-secret' not in response.error.message
    load_ctx.assert_not_called()
    assert server.requests == []


@pytest.mark.asyncio
async def test_lists_nothing_and_calls_no_models_endpoint() -> None:
    """Bedrock Runtime's /openai/v1 has no /models, so list_actions stays empty and sends no request."""
    server = FakeBedrock()
    bedrock = _bedrock(server, region='us-east-1')

    assert await bedrock.list_actions() == []
    assert server.requests == []
