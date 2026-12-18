# Genkit OpenAI Plugin

OpenAI model provider for Genkit, plus `OpenAICompatible` for any other server
that speaks the OpenAI API.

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
`base_url=` points the plugin at a proxy or gateway in front of OpenAI. Pass the
URL up to and including `/v1`; the SDK appends `/chat/completions`. Any other
`AsyncOpenAI` setting goes in `client_options`:

```python
OpenAI(
    api_key=key,
    base_url='https://llm-gateway.example.com/v1',
    client_options={'organization': 'org-123', 'timeout': 30, 'max_retries': 5},
)
```

For a server that isn't OpenAI, use `OpenAICompatible` below.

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

## Responses API

`OpenAI()` serves chat models over Chat Completions or the Responses API
(`/v1/responses`). Models that OpenAI serves only on Responses, such as
`gpt-5.5-pro` and `gpt-5.3-codex`, use it by default on OpenAI's own host.
Any other model uses it when you ask:

```python
# 1. Pin one model to the Responses API
res = await ai.generate(model=OpenAI.responses_model('gpt-6-astra'), prompt='Plan a tasting menu.', tools=['get_menu'])

# 2. Or every model of the plugin; a request can still pick Chat Completions
ai = Genkit(plugins=[OpenAI(transport='responses')])
res = await ai.generate(model=OpenAI.gpt('gpt-5.5'), prompt='hi', config={'transport': 'chat_completions'})

# 3. Built-in tools go in config tools, sent after any Genkit tools
res = await ai.generate(
    model=OpenAI.responses_model('gpt-5.4-nano'),
    prompt='What opened on our street this week?',
    config={'tools': [{'type': 'web_search'}], 'reasoning_summary': 'auto'},
)
```

- Config `tools` takes only tools OpenAI runs. A tool your app would have to
  run (`function`, `custom`, `computer`, `shell`, `apply_patch`, ...) raises
  `INVALID_ARGUMENT`: pass it to `generate(tools=[...])` as a Genkit tool. An
  `mcp` tool raises too unless its `require_approval` is `'never'`, because
  the plugin can't answer an approval request.
- `store` decides whether OpenAI keeps the new response. Unset, it is false,
  so requests are stateless and replay the history from the messages, unless
  `previous_response_id` is set, which makes it true. With `store: false`, a
  request to a reasoning model also sends
  `include: ['reasoning.encrypted_content']`, merged with any `include` you
  pass, so reasoning can be sent back on the next turn. The reply
  keeps each output item in `part.metadata['openai']['item']`, without the
  content the part holds, and the next turn rebuilds the item from it. Edit a
  part and the edit is what is sent. Encrypted reasoning, `phase` and built-in
  tool calls survive the replay. Items with no Genkit part (`web_search_call`,
  `code_interpreter_call`, ...) come back as `custom` parts that
  `response.text` skips.
- The model message carries `metadata['openai']['responseId']`, and
  `previousResponseId` when the response chained on one. When a model message
  in the history has the `previous_response_id` you set as its `responseId`,
  or comes from a stored response whose `previousResponseId` is that id, the
  request chains on the newest model message from a stored response from
  there on, else on that message, and sends only the leading system messages
  and the messages after the one it chains on. Otherwise it chains on
  `previous_response_id` and sends every message.
- With `store: True` and no `previous_response_id`, the request chains on the
  newest model message from a stored response in the history, and sends only
  the leading system messages and the messages after it, so a stored tool loop
  sends only the tool output. With no such message it sends every message. A
  chained request never sends the messages up to the one it chains on, so
  edits to them have no effect.
- With `previous_response_id` and `store: False`, the request still chains,
  but OpenAI does not keep the new response, so no later request can chain on
  it. Keep `previous_response_id` on the stored response: the next turn chains
  there and sends the unstored turn again from the history in `messages`. A
  prompt-only turn has no copy of it, so the model does not see that turn.
- Set `store: True` for multi-turn image generation: an image from an
  unstored response is not sent back on the next turn.
- Citations are in `part.metadata['openai']['annotations']`.
- `previous_response_id`, `reasoning_summary`, `strict` and `tools` work only
  on Responses and raise on Chat Completions. On Responses,
  `stop_sequences` (unless empty), `response_format`, `n` (unless 1), `seed`,
  `modalities` (unless `['text']`), `audio` and `web_search_options` raise
  `INVALID_ARGUMENT`, and the other Chat Completions-only fields
  (`frequency_penalty`, `logit_bias`, ...) are not sent.
- `gpt-6-astra` and `gpt-6.1-sol` take function tools only on Responses. A
  tool request to them on Chat Completions raises `INVALID_ARGUMENT` on
  OpenAI's own host; behind another `base_url` it goes out unchanged.
- Behind another `base_url` the default stays Chat Completions; set
  `transport='responses'` for a gateway that serves it.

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

## Structured output

OpenAI only accepts an object at the root of an output schema, so `OpenAI()`
sends any other schema (a list, enum or scalar, such as `output_schema=int`,
a `str` Enum or `{'type': 'array', 'items': {'type': 'string'}}`) as the
`value` property of an object and unwraps the reply. `response.output` and
the streamed chunks hold the value itself. Requests to Mistral are sent
unwrapped.

## Any OpenAI-compatible server

`OpenAICompatible` connects any server that speaks the OpenAI API (OpenRouter,
Together, Groq, vLLM, LiteLLM, a local model server) under a name you pick.
Models register as `<name>/<id>`, and `<id>` is sent exactly as the server
spells it.

```python
from genkit import Genkit
from genkit_openai import OpenAI, OpenAICompatible

# 1. Name the server; its models become openrouter/<id>
openrouter = OpenAICompatible(name='openrouter', base_url='https://openrouter.ai/api/v1', api_key=key)

# 2. Run it beside OpenAI's own API
ai = Genkit(plugins=[OpenAI(), openrouter])

# 3. Use the server's own ids, slashes and all
res = await ai.generate(model=openrouter.model('meta-llama/llama-3.3-70b-instruct'), prompt='Name a bakery.')
print(res.text)
# => Rise & Shine Bakehouse

# 4. Embedders resolve the same way
vectors = await ai.embed(embedder='openrouter/openai/text-embedding-3-small', content='Mushroom Risotto')
```

- There's no built-in model list. Any id resolves when you call it, and the
  Dev UI lists what the server's `/models` returns. A server without `/models`
  lists nothing; calls still work.
- Give each server its own `name`. Several `OpenAICompatible` plugins and an
  `OpenAI()` can run in one app.
- `api_key=None` is for servers that need no key. `OPENAI_API_KEY`,
  `OPENAI_ORG_ID`, and `OPENAI_PROJECT_ID` are never read, so OpenAI account
  credentials and headers don't go to another server.
- `model(id)` never strips `<name>/` from `id`, so provider-prefixed server ids
  such as `openrouter.model('openrouter/auto')` go out unchanged.
- For a token that expires, pass an async function as `api_key`. The SDK
  awaits it before each request:

  ```python
  async def gateway_token() -> str:
      return await token_cache.get()

  OpenAICompatible(name='gateway', base_url='https://llm-gateway.example.com/v1', api_key=gateway_token)
  ```

- A per-request key in `context={'secrets': {'api_key': ...}}` replaces the
  plugin key for that call.
- `OpenAIConfig` is the config for every model. A server may ignore fields it
  doesn't support, or reject them.

### Model Garden on Google Cloud

Instead of wiring `base_url=` and a token function by hand, pass
`backend=GoogleCloud()` to serve Model Garden's OpenAI-compatible models
(Llama, Mistral, and others) billed to your Google Cloud project with
application default credentials.

```bash
uv add 'genkit-openai[google-cloud]'
```

```python
from genkit import Genkit
from genkit_openai import GoogleCloud, OpenAICompatible

# 1. Model Garden through your gcloud login; the endpoint and token are handled
garden = OpenAICompatible(backend=GoogleCloud(project='bistro-prod', location='us-central1'))
ai = Genkit(plugins=[garden])

# 2. The ref helper gives the ref for any Model Garden model on the OpenAI-compatible endpoint
res = await ai.generate(model=garden.model('meta/llama-3.3-70b-instruct-maas'), prompt='Suggest a dish.')
print(res.text)
# => Grilled salmon with lemon and dill
```

First-time setup:

1. Log in and pick a project with billing: `gcloud auth login`, then
   `gcloud config set project YOUR_PROJECT_ID`.
2. Turn on the API: `gcloud services enable aiplatform.googleapis.com`.
3. Enable the model on its Model Garden card in the Google Cloud console, and
   accept its terms. You do this once per model, per project.
4. Give your code access to your login: `gcloud auth application-default login`.

- `project` comes from `GoogleCloud(project=...)`, then `GCLOUD_PROJECT`,
  `GOOGLE_CLOUD_PROJECT`, then your credentials. `location` comes from
  `GoogleCloud(location=...)`, then `GOOGLE_CLOUD_LOCATION` (not
  `GOOGLE_CLOUD_REGION`), then `us-central1`; most open models are regional.
- Pass `base_url=` to override the derived endpoint (for example, Private
  Service Connect) while keeping Google Cloud credentials; `project` is not
  required when `base_url=` is set.
- `name` defaults to `modelgarden` (refs are `modelgarden/<publisher>/<model>`).
  Pass another `name=` to use a different namespace, for example to run two
  regions or projects side by side.
- Model Garden has no model list endpoint, so the Dev UI lists nothing for
  this plugin. Any model id resolves when you call it.
- A missing or stale login fails the call with `FAILED_PRECONDITION` and the
  `gcloud` command that fixes it. The next call retries after you log in.
- A key in `context={'secrets': {'api_key': ...}}` fails with
  `FAILED_PRECONDITION`: every call bills the project.
- For Claude on Google Cloud, use `Anthropic(backend=GoogleCloud())` from
  `genkit-anthropic[google-cloud]`.

## Mistral

`Mistral()` registers Mistral's models and embedders under `mistral/`, as the
JS and Dart SDKs do, so it can sit beside `OpenAI()`:

```python
from genkit import Genkit
from genkit_openai import Mistral, OpenAI

# The Mistral key comes from MISTRAL_API_KEY, the OpenAI one from OPENAI_API_KEY.
ai = Genkit(plugins=[OpenAI(), Mistral()])

res = await ai.generate(
    model=Mistral.model('mistral-small-latest'),  # or 'mistral/mistral-small-latest'
    prompt='Suggest 2 names for a French bakery.',
    config={'temperature': 0.3, 'seed': 42, 'max_output_tokens': 200},
)

embeddings = await ai.embed(embedder='mistral/mistral-embed', content='croissant')
```

`Mistral()` is `OpenAI(provider='mistral')`. `OpenAI(base_url=...)` with one of
Mistral's hosts (`OPENAI_BASE_URL` too) is the same plugin, also named
`mistral`. Its key comes from `api_key=` or `MISTRAL_API_KEY`, never
`OPENAI_API_KEY`. The EU and US endpoints, `https://api.eu.mistral.ai/v1` and
`https://api.us.mistral.ai/v1`, work the same way.

At startup it registers Mistral's own catalog, not OpenAI's:
`mistral-large-latest`, `mistral-large-4`, `mistral-small-latest`,
`ministral-14b-latest`, `ministral-8b-latest`, `ministral-3b-latest`,
`codestral-latest` and `mistral-medium-latest` (deprecated by Mistral), and
the `mistral-embed` (1024 dimensions) and `codestral-embed` (1536) embedders.
The Dev UI's model list comes from Mistral's `/models`, read by each entry's
`capabilities`: ids with `embed` are embedders, entries with `completion_chat`
are chat models, and OCR, moderation, transcription and speech models are left
out. A model outside the catalog takes tool and image support from
`function_calling` and `vision`. Any other id still resolves as a chat model
when named, e.g. `mistral/magistral-medium-latest`.

A gateway in front of Mistral on another host needs `Mistral(base_url=...)`
(or `provider='mistral'`); without it the plugin can't tell the API behind it
is Mistral's and sends OpenAI's field names, which Mistral rejects. Pass the
gateway's own key as `api_key=`, or the plugin reads `MISTRAL_API_KEY`:

```python
Mistral(base_url='https://llm-gateway.example.com/v1', api_key=gateway_key)
```

`Mistral()` with no `base_url` goes to `https://api.mistral.ai/v1`;
`OPENAI_BASE_URL` isn't read then.

Mistral rejects any request field it doesn't declare, so with a Mistral host
(or `provider='mistral'`) the plugin sends Mistral's names for the settings
that differ:

- `max_output_tokens` goes out as `max_tokens`, never `max_completion_tokens`,
  even with `reasoning_effort` set.
- `seed` goes out as `random_seed`.
- `top_k` is refused before the request goes out: Mistral's models reject
  `top_k` sampling. So are `logprobs=True` and any `top_logprobs`: Mistral's
  models answer "Logprobs are not enabled for this model". `logprobs=False`
  is left out of the request.
- `reasoning_effort` also takes `'max'`, which Mistral's API declares. Other
  targets refuse it on Chat Completions before the request goes out; `OpenAI()`
  sends it over the Responses API, where only some models accept it.
  Which values a model accepts varies: Mistral Small takes `none` and `high`,
  Mistral Large `low`, `medium` and `high`.
- Streaming sends no `stream_options`; Mistral reports usage on the last chunk
  without it.
- An embedder's `dimensions` goes out as `output_dimension`.
- Media other than images, such as a PDF, is refused before the request goes
  out: every media part goes out as `image_url`. The type comes from the part's
  `content_type`, else a `data:` URL's header; a remote URL with neither is
  sent as an image.
- OpenAI-only settings Mistral doesn't declare are left out of the request,
  with a warning in the log: `verbosity`, `safety_identifier`, `store`,
  `logit_bias`, `prompt_cache_retention`, `web_search_options`, `modalities`
  and `audio`. Mistral would fail the call with a 422 naming them.
  `service_tier`, `prompt_cache_key`, `metadata`, `prediction` and
  `parallel_tool_calls` are Mistral fields too and go out as given
  (`service_tier` takes only `auto` or `standard_only`).
- `extra` gets the same renames: `seed` and `max_completion_tokens` there go
  out as `random_seed` and `max_tokens`, and `stream_options` is dropped.
  Nothing else in `extra` is dropped.

With `reasoning_effort` set, replies carry their reasoning in `thinking`
chunks. Each comes back as its own reasoning part, in the order it came among
the text, with its own signature in `metadata['thoughtSignature']`; a streamed
reply's final message keeps the same order and joins each chunk's fragments
back into one part, ending a part at the fragment that carries a signature. On the next turn each part goes back to Mistral as its own
`thinking` chunk, in order, as Mistral asks, so a signature stays with the text
it signs. Only reasoning that came from Mistral goes back: each such part is
marked `metadata['reasoningSource'] == 'mistral'`, which survives saving the
history as JSON. Reasoning another model left in a mixed history is dropped.

Mistral-only fields like `min_tokens` go in `extra`.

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
- `OpenAICompatible(backend=GoogleCloud())` refuses `context.secrets` keys with
  `FAILED_PRECONDITION`: every call authenticates with Google Cloud credentials
  and bills the project.
