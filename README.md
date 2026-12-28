# LiteLLM TypeScript — LLM routing and an OpenAI-compatible gateway

Send chat, streaming and embedding requests to multiple model providers from Node.js. Route traffic across deployments, cache responses or expose one HTTP endpoint to your applications. This independent SDK follows [LiteLLM conventions](https://docs.litellm.ai/docs/).

Node.js 22.15+ · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/litellm-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/litellm-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

## Quick start

Run two offline examples from the checkout.

```sh
npm ci
npm run build
node examples/router.mjs
node examples/gateway.mjs
```

The [router](examples/router.mjs) sends a request to a backup deployment and serves the repeat request from cache. Look for `Paris` and `travel cache_hit`. The [gateway](examples/gateway.mjs) starts a local HTTP listener, prints character and word counts for two phrases, then closes it.

## Ask a model

With Ollama serving `qwen2.5:0.5b` locally, save this as `chat.mjs` in the built checkout and run `node chat.mjs`. The model prefix selects the provider.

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

[Streaming and provider setup](GUIDE.md#ask-a-model) · [Routing](GUIDE.md#route-across-deployments) · [Run the gateway](GUIDE.md#run-the-gateway) · [Spend controls](GUIDE.md#access-and-spend)
