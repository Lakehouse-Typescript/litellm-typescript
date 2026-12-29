# LiteLLM TypeScript

Give your Node.js app one API for chat and embeddings across model providers. Route requests, stream replies and cache results, or serve an OpenAI-compatible HTTP endpoint. This independent SDK follows [LiteLLM conventions](https://docs.litellm.ai/docs/).

Node.js 22.15+ · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/litellm-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/litellm-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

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

[Streaming and provider setup](GUIDE.md#ask-a-model) · [Routing](GUIDE.md#route-across-deployments) · [Run the gateway](GUIDE.md#run-the-gateway) · [Spend controls](GUIDE.md#access-and-spend)
