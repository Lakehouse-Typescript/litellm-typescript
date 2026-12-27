# LiteLLM TypeScript

Call several model providers through one TypeScript interface, route requests across deployments, or run an OpenAI-compatible HTTP gateway. This independent Node.js library follows selected [LiteLLM SDK and gateway conventions](https://docs.litellm.ai/docs/). Provider calls use native HTTP and run directly from Node.js.

Node.js 22.15+ · ESM · [Quick start](#quick-start) · [Routing](#route-across-deployments) · [Providers and features](FEATURES.md) · [Gateway](#run-the-gateway) · [Examples](examples) · [Apache 2.0](LICENSE)

## Quick start

From the checkout, build the package and run two offline examples.

```sh
npm ci
npm run build
node examples/router.mjs
node examples/gateway.mjs
```

The router example uses a local fixture to show how one busy deployment hands off to a second deployment. A repeated request reads from the cache.

```text
primary failure
backup success
Paris
travel cache_hit
```

The gateway example starts an HTTP listener on a free loopback port. It sends two phrases through the SDK, prints character and word counts from a fixture, and closes the listener.

To install in another project, run `npm pack` here and install the archive there.

```sh
npm install /path/to/litellm-typescript-0.1.0.tgz
```

## Ask a model

The model prefix selects the provider. The example uses a local Ollama
server. For a client that already speaks HTTP, see [Run the gateway](#run-the-gateway).

With Ollama serving `qwen2.5:0.5b`, use the TypeScript API or run `node examples/stream.mjs`.

To reuse an existing Ollama server and model, run
`MODEL=ollama_chat/smollm2:135m node examples/stream.mjs` from the built checkout.
Set `API_BASE` to the server root if it uses an address other than
`http://127.0.0.1:11434`. This example connects directly to Ollama over HTTP.

```ts
import { completion } from 'litellm-typescript';

const reply = await completion({
  model: 'ollama_chat/qwen2.5:0.5b',
  messages: [{ role: 'user', content: 'What is the capital of France?' }],
  temperature: 0,
  max_tokens: 32,
});

console.log(reply.choices[0].message.content, reply.usage);
```

Use `stream: true` for an async iterator. Pass `stream_options.include_usage` to receive the provider's token totals. Iteration starts the HTTP request. Breaking out of the loop releases the upstream stream.

```ts
import { completion } from 'litellm-typescript';

const stream = await completion({
  model: 'ollama_chat/qwen2.5:0.5b',
  messages: [{ role: 'user', content: 'Explain a lunar eclipse in one sentence.' }],
  stream: true,
  stream_options: { include_usage: true },
  signal: AbortSignal.timeout(30_000),
});

for await (const chunk of stream) {
  const text = chunk.choices[0]?.delta.content;
  if (text) process.stdout.write(text);
  if (chunk.usage) console.log('\nTokens', chunk.usage.total_tokens);
}
```

For an OpenAI-compatible endpoint, give `api_base` the complete API root, including the version path. Set `api_key` for an authenticated endpoint. The provider prefix selects the format, and the rest of the model name reaches the server.

```ts
import { LiteLLM } from 'litellm-typescript';

const client = new LiteLLM({
  api_base: 'http://127.0.0.1:8000/v1',
  api_key: process.env.VLLM_API_KEY,
  timeout: 45,
});

const result = await client.chat.completions.create({
  model: 'openai/local',
  messages: [{ role: 'user', content: 'Name a bright star.' }],
});
console.log(result.choices[0].message.content);
```

## Route across deployments

Group deployments under a public model name. Here `travel` prefers the least busy of two local servers. A retry can use the other server. Once a stream delivers its first chunk, it stays with that deployment.

```ts
import { Router } from 'litellm-typescript';

const router = new Router({
  model_list: [
    { model_name: 'travel', litellm_params: { model: 'ollama_chat/qwen2.5:0.5b' } },
    {
      model_name: 'travel',
      litellm_params: { model: 'hosted_vllm/local', api_base: 'http://127.0.0.1:8000/v1' },
    },
  ],
  routing_strategy: 'least-busy',
  num_retries: 1,
  timeout: 60,
});

const result = await router.completion({
  model: 'travel',
  messages: [{ role: 'user', content: 'Name a city on the Danube.' }],
});
console.log(result.choices[0].message.content);
console.table(router.stats());
```

## Run the gateway

The [example configuration](examples/gateway.yaml) exposes `chat` and `search` using a local Ollama server with `qwen2.5:0.5b` and `all-minilm`. The following commands create a session key and start the gateway in the background.

```sh
export LITELLM_MASTER_KEY="$(node -p "require('node:crypto').randomBytes(32).toString('hex')")"
node dist/cli.js check --config examples/gateway.yaml
node dist/cli.js serve --config examples/gateway.yaml &
gateway_pid=$!
```

Once the gateway prints its listening address, use the same shell to discover
the models, stream a reply, and request embeddings. To try [scoped access](#access-and-spend),
keep the gateway running until you finish that example, then run the final
`kill` command below.

```sh
curl --fail-with-body http://127.0.0.1:4000/v1/models \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY"

curl --fail-with-body -N http://127.0.0.1:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"Name a moon of Jupiter."}],"stream":true}'

curl --fail-with-body http://127.0.0.1:4000/v1/embeddings \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"search","input":["coffee","tea"]}'

kill "$gateway_pid"
```

An installed package provides `litellm-ts` and `litellm-typescript`. Run `npx litellm-ts --help` for the CLI. The gateway binds to `127.0.0.1:4000` by default. Use a master key or scoped virtual keys for a network listener and put TLS at your network boundary.

## Access and spend

A master key can issue a virtual key for a subset of model names. While the gateway is running, save the returned `key` for the client. Use it as the bearer token with the gateway's `/v1` base URL.

```sh
curl --fail-with-body http://127.0.0.1:4000/key/generate \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'Content-Type: application/json' \
  -d '{"key_alias":"search-demo","models":["search"],"duration":"2h","rpm_limit":30}'
```

Set `general_settings.database_path` to a dedicated SQLite file to retain key policies, expiration, revocations and spend across restarts. The default store lives in the gateway process. See [access, pricing and budget behavior](FEATURES.md#access-and-accounting) for metering details.

## Development

| Command | What it checks |
| --- | --- |
| `npm run build` | ESM output and declaration files |
| `npm run typecheck` | Strict source and consumer type checks |
| `npm test` | Offline provider, router, gateway, persistence, CLI and client integration tests |
| `npm run format:check` | Source, tests, scripts and examples |
| `npm run test:package` | Clean archive install, entry points, commands, examples and documentation types |
| `npm run test:reference` | Compare shared response fields with Python LiteLLM on loopback HTTP fixtures |
| `npm run test:models` | Real inference through local Ollama and vLLM servers |

For the optional reference suite, create a local environment or point `LITELLM_PYTHON` to a Python interpreter with `litellm-core` installed.

```sh
python3 -m venv .local/reference
.local/reference/bin/python -m pip install litellm-core
npm run test:reference
```

The model suite uses built sibling checkouts of `ollama-typescript` and `vllm-typescript` and the Ollama model store with `qwen2.5:0.5b`, `smollm2:135m` and `all-minilm`. Set `OLLAMA_TS_ROOT`, `VLLM_TS_ROOT` and `OLLAMA_TS_MODELS` to choose paths. The full setup is in [scripts/models.mjs](scripts/models.mjs).
