# LiteLLM TypeScript - Route chat and embeddings across model providers

Give your Node.js app one API for chat and embeddings across model providers. Route requests, stream replies and cache results, or serve an OpenAI-compatible HTTP endpoint. This independent SDK follows [LiteLLM conventions](https://docs.litellm.ai/docs/).

Node.js 22.15+ · [Quick start](#quick-start) · [Install from source](#install-from-source) · [CLI](#command-line) · [Features](https://github.com/Lakehouse-Typescript/litellm-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/litellm-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

## Quick start

Try routing and caching with local sample replies. Start in the repository root.

```sh
npm ci
npm run build
node examples/router.mjs
node examples/gateway.mjs
```

- The [router](examples/router.mjs) gets `Paris` from the backup deployment. On the second request, `travel cache_hit` confirms that the router reused the reply.
- The [gateway](examples/gateway.mjs) uses a temporary HTTP endpoint to return character and word counts for two phrases, then shuts down.

## Ask a model

With Ollama running locally and `qwen2.5:0.5b` available, save this as `chat.mjs` in the repository root and run `node chat.mjs`. The `ollama_chat/` prefix routes the request to Ollama.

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

## Command line

After `npm run build`, use `node dist/cli.js --help` for options or `node dist/cli.js --version` to check the version. The installed command is `litellm-ts`.

Set `LITELLM_MASTER_KEY` for the sample gateway, then run `node dist/cli.js check --config examples/gateway.yaml`. The check lists `chat` and `search`. The [streaming example](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs/blob/main/docs/guides/independent-packages.md#stream-a-chat-response) compares the reply on both sides of a proxy.

[Streaming and provider setup](GUIDE.md#ask-a-model) · [Routing](GUIDE.md#route-across-deployments) · [Run the gateway](GUIDE.md#run-the-gateway) · [Spend controls](GUIDE.md#access-and-spend)

## Run the example locally

From the repository root, run `npm run demo` after installing dependencies to try the [local example](examples/router.mjs). The local fixture routes the request to the backup and serves the next response from cache.

## Install from source

### Run the local CLI

After `npm install` and `npm run build` in the repository root, use these commands to see the options and version for `litellm-ts`.

```sh
npm run --silent cli -- --help
npm run --silent cli -- --version
```

### Test the npm archive

Pack the checkout and install the archive in a temporary project. The final command prints the version of `litellm-ts` from that project.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
"$app/node_modules/.bin/litellm-ts" --version
```
