# Genkit OpenAI Plugin

OpenAI-compatible model provider for Genkit (OpenAI, Azure OpenAI, and other
compatible endpoints).

> **Building with a coding agent? Install the Genkit Python skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-python
> ```
>
> It teaches your agent the current Genkit Python APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

## Installation

```bash
uv add genkit-openai
```

## Usage

```python
from genkit import Genkit
from genkit_openai import OpenAI

ai = Genkit(plugins=[OpenAI()])


async def main() -> None:
    res = await ai.generate(
        model=OpenAI.gpt('gpt-5.2'),
        prompt='Suggest 2 catchy names for an AI newsletter.',
    )
    print(res.text)
    # => 1. The Neural Brief
    #    2. Prompt & Circumstance


if __name__ == '__main__':
    ai.run_main(main())
```

Set `OPENAI_API_KEY` in the environment, or pass `api_key=` to `OpenAI()`.
`base_url=` points the plugin at another OpenAI-compatible server. Pass the URL
up to and including `/v1`; the SDK appends `/chat/completions`. Any other
`AsyncOpenAI` setting goes in `client_options`:

```python
OpenAI(
    api_key=key,
    base_url='https://openrouter.ai/api/v1',
    client_options={'organization': 'org-123', 'timeout': 30, 'max_retries': 5},
)
```

## Tools on reasoning models

On Chat Completions, some reasoning models, such as `gpt-6-sol`, accept
function tools only with `reasoning_effort='none'` and do not default to it.
Set it when you pass tools:

```python
res = await ai.generate(
    model=OpenAI.gpt('gpt-6-sol'),
    prompt='What is the weather in Paris?',
    tools=['get_weather'],
    config={'reasoning_effort': 'none'},
)
```

## Model discovery

Discovery lists the host's `/v1/models` ids, minus ids this plugin cannot
serve on that host. A hidden id still resolves by name. Ids that OpenAI has
shut down are not registered at startup. They resolve by name with generic
capabilities, for OpenAI-compatible hosts that still serve them. A dated
snapshot such as `gpt-5-2025-08-07` takes the capabilities and stage of its
alias.

## Image quality

`quality='xhigh'` and `quality='max'` work only on models that accept them.
On `gpt-image-2` and older GPT Image models they fail before the request is
sent. To send one anyway, pass it as `extra={'quality': 'xhigh'}`.

## Config

`config` takes the settings `OpenAIConfig` declares. Any other key raises
before the request is sent, so a typo fails by name:

```python
res = await ai.generate(
    model=OpenAI.gpt('gpt-5.5'),
    prompt='Write a haiku about the sea.',
    config={
        'reasoning_effort': 'low',
        'max_output_tokens': 200,  # caps reply length
        'extra': {'user': 'diner-42'},  # a field OpenAIConfig doesn't declare
    },
)
```

- `max_output_tokens` (`maxOutputTokens` in the Dev UI) caps reply length.
  It goes out as `max_tokens`, or as `max_completion_tokens` on reasoning
  models and whenever `reasoning_effort` is set. `stop_sequences` goes out as
  `stop`. OpenAI's own names (`max_tokens`, `max_completion_tokens`, `stop`)
  are not declared on `OpenAIConfig`, so passing them at the top level raises
  `INVALID_ARGUMENT`.
- `extra` goes out as top-level request body fields. A key in `extra`
  replaces a setting of the same name (including `max_tokens` or
  `max_completion_tokens` for OpenAI-compatible servers). An API key in
  `config` or `extra` raises `INVALID_ARGUMENT`; it belongs in
  `context.secrets`.

## Per-request API key

To bill a call to someone else's OpenAI account, pass their key in
`context.secrets`. It's used for that call only, on every model and embedder
the plugin serves:

```python
res = await ai.generate(
    model=OpenAI.gpt('gpt-5.5'),
    prompt='hi',
    context={'secrets': {'api_key': tenant_key}},
)
```

- `apiKey` works as well as `api_key`. Other entries in `context.secrets`
  are left alone, so a call whose secrets hold no key runs on the plugin's
  key. A key that is blank or not a string raises `INVALID_ARGUMENT`.
- The tenant call sends only the tenant's key. The plugin's `organization`,
  `project`, `OPENAI_ORG_ID` and `OPENAI_PROJECT_ID` are left off; `base_url`,
  timeouts and other `default_headers` carry over. A plugin whose
  `default_headers` pin `Authorization` refuses a tenant key with
  `FAILED_PRECONDITION`.
- The plugin doesn't need a key of its own: `OpenAI()` with no
  `OPENAI_API_KEY` serves every `generate()` or `embed()` call that brings a
  key in `context.secrets`, and a call without one fails with
  `FAILED_PRECONDITION`.
- Embedders read the same key:
  `ai.embed(..., context={'secrets': {'api_key': tenant_key}})`. A call
  without one runs on the plugin's key.
