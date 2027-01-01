# Provider and gateway reference

[Project overview](README.md) · [Quick start](README.md#quick-start) · [CLI](README.md#command-line) · [Guide](GUIDE.md)

[Providers](#providers) · [Calls and endpoints](#calls-and-endpoints) · [Streaming and batching](#streaming-and-batching) · [Routing and reliability](#routing-and-reliability) · [Access and accounting](#access-and-accounting) · [Error handling](#error-handling)

[Examples](examples) · [LiteLLM routing conventions](https://docs.litellm.ai/docs/routing) · [Configuration reference](https://docs.litellm.ai/docs/proxy/configs)

## Providers

The SDK takes `provider/model` strings. `getLLMProvider` splits the first slash and preserves the rest of the ID. Bare `claude-` and `gemini-` IDs select their native adapters. Other bare IDs use the OpenAI format. Use `custom_llm_provider` to choose a provider explicitly.

| Prefix | HTTP interface | Default API root | Credential |
| --- | --- | --- | --- |
| `openai` | OpenAI-compatible | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| `hosted_vllm`, `vllm` | OpenAI-compatible | `http://127.0.0.1:8000/v1` | `HOSTED_VLLM_API_KEY` |
| `litellm_proxy` | OpenAI-compatible | `http://127.0.0.1:4000/v1` | `LITELLM_API_KEY` |
| `azure` | Deployment paths or v1 | `AZURE_API_BASE` | `AZURE_API_KEY` |
| `anthropic` | Messages | `https://api.anthropic.com` | `ANTHROPIC_API_KEY` |
| `gemini` | GenerateContent and batch embeddings | `https://generativelanguage.googleapis.com/v1beta` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` |
| `ollama`, `ollama_chat` | Native chat and embed | `http://127.0.0.1:11434` | `OLLAMA_API_KEY` |
| `groq` | OpenAI-compatible | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` |
| `deepseek` | OpenAI-compatible | `https://api.deepseek.com` | `DEEPSEEK_API_KEY` |
| `openrouter` | OpenAI-compatible | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` |
| `mistral` | OpenAI-compatible | `https://api.mistral.ai/v1` | `MISTRAL_API_KEY` |
| `xai` | OpenAI-compatible | `https://api.x.ai/v1` | `XAI_API_KEY` |

Use the corresponding `*_API_BASE` variable for a provider-wide root. `OPENAI_BASE_URL` also works for OpenAI. The SDK uses environment credentials for provider defaults and environment-configured roots. For a custom `api_base`, supply its matching `api_key` directly. Azure resource roots use `api_version`, `AZURE_API_VERSION`, or `2024-10-21` in that order. A root ending in `/openai/v1` selects Azure's v1 paths.

## Calls and endpoints

The top-level functions, `LiteLLM` client, and `Router` share a request format. `client.chat.completions.create` and `client.embeddings.create` are convenient aliases.

| SDK call | Gateway POST path | Formats |
| --- | --- | --- |
| `completion` | `/v1/chat/completions` | OpenAI-compatible, Anthropic, Gemini, Ollama |
| `embedding` | `/v1/embeddings` | OpenAI-compatible, Gemini, Ollama |
| `textCompletion` | `/v1/completions` | OpenAI-compatible servers, Ollama |
| `responses` | `/v1/responses` | Compatible Responses servers |
| `moderation` | `/v1/moderations` | Compatible moderation servers |
| `imageGeneration` | `/v1/images/generations` | Compatible image servers |
| `rerank` | `/v1/rerank`, `/v2/rerank` | Compatible rerank servers including vLLM |

Unversioned routes are also available. Supported operations and generation options depend on the upstream model. Compatible endpoints receive the original inference fields. Native chat adapters translate messages, tool calls and results, token limits, stop sequences, sampling parameters, images and structured output into each provider's format. Use base64 image data URLs for portable image inputs and `response_format.type: 'json_schema'` for structured responses.

```ts
import { embedding, completionCost } from 'litellm-typescript';

const result = await embedding({
  model: 'ollama/all-minilm',
  input: ['A train goes by', 'A puppy runs'],
});
console.log(result.data.map(row => row.embedding.length));
console.log(completionCost(result, { input_cost_per_token: 0, output_cost_per_token: 0 }));
```

`encoding_format: 'base64'` returns little-endian float32 bytes as base64 strings. The default is an array of numbers for each input. Ollama accepts text through `/api/embed` and token IDs through `/v1/embeddings` on compatible servers. Choose an Ollama API root ending in `/v1` to send both input forms through the compatible route.

### Send embeddings to a vector index

`embeddingMatrix` places each vector at its original input index, including results delivered out of order. It accepts numeric and base64 rows, validates their dimensions and finite values, and packs the batch into one row-major `Float32Array`.

```ts
import { embedding, embeddingMatrix } from 'litellm-typescript';

const result = await embedding({
  model: 'vllm/encoder',
  input: ['printed receipt', 'return label'],
  encoding_format: 'base64',
});
const { data, rows, dimensions } = embeddingMatrix(result);
for (let i = 0; i < rows; i++) {
  const vector = data.subarray(i * dimensions, (i + 1) * dimensions);
  console.log(i, vector.length);
}
```

To reuse storage, pass `embeddingMatrix(result, { out })` with a `Float32Array` of exactly `rows * dimensions` elements. A subarray works too. Validation completes before any writes. Copy a row with `slice` if it should outlive the next batch.

For reranking, set `return_documents: false` to retrieve scores and source indices while keeping the original documents in your application. The client checks the result count, index range, uniqueness and finite scores.

## Streaming and batching

`completion`, `textCompletion` and `responses` accept `stream: true`. Chat and text stream choices carry deltas or text. Responses streams carry typed events. `collectStream` consumes a chat stream and merges text, reasoning, refusal, indexed function calls and token scores. `streamChunkBuilder` accepts an iterable of collected chat chunks.

`collectTextStream` merges text completions by choice index and preserves the provider’s token offsets, sampled log probabilities and alternatives. Both collectors retain usage, token IDs and stop reasons when supplied by the server. For example, a vLLM server can include token IDs with `return_token_ids: true` and report running counts with `stream_options: { include_usage: true, continuous_usage_stats: true }`.

```ts
import { collectTextStream, textCompletion } from 'litellm-typescript';

const result = await collectTextStream(await textCompletion({
  model: 'ollama/smollm2:135m',
  prompt: 'The next station is',
  stream: true,
  stream_options: { include_usage: true },
  max_tokens: 16,
  logprobs: 2,
}));
for (const choice of result.choices) {
  console.log(choice.text, choice.logprobs?.text_offset);
}
```

Ollama text completions use `/v1/completions`. Ollama chat uses `/api/chat` by default, including `logprobs` and `top_logprobs`. An `api_base` ending in `/v1` selects compatible chat and embeddings. Both Ollama routes preserve text part boundaries with a newline. Chat scores retain the original bytes, including tokens that complete a UTF-8 character in a later event.

```ts
import { completion, collectStream } from 'litellm-typescript';

const result = await collectStream(await completion({
  model: 'ollama_chat/qwen2.5:0.5b',
  messages: [{ role: 'user', content: 'Check stock for the grinder.' }],
  tools: [{
    type: 'function',
    function: {
      name: 'stock',
      description: 'Read stock by product name.',
      parameters: {
        type: 'object',
        properties: { product: { type: 'string' } },
        required: ['product'],
      },
    },
  }],
  stream: true,
}));

for (const call of result.choices[0].message.tool_calls ?? []) {
  console.log(call.id, call.function.name, call.function.arguments);
}
```

The application validates tool arguments and executes the selected function. For a follow-up turn, append the assistant message and a `tool` message containing the matching `tool_call_id` and a string result.

`batchCompletion(requests, { maxConcurrency: 8, returnExceptions: true })` processes complete chat requests in parallel and keeps input order. The default rejects on the first error and stops scheduling further work. With `returnExceptions`, a failed request contributes an `Error` at its own position.

## Routing and reliability

Configure the router directly, or use [YAML](examples/gateway.yaml) or JSON with `loadConfig` and `parseConfig`. Environment references take the form `os.environ/NAME`. The CLI's `check` command validates configuration before a listener starts.

```ts
import { loadConfig, startProxy } from 'litellm-typescript/proxy';

const options = await loadConfig('examples/gateway.yaml');
const gateway = await startProxy({ ...options, port: 0 });
console.log(gateway.url);
await gateway.close();
```

Each `model_list` entry has a public `model_name` and `litellm_params.model` for the upstream. Reuse the public name for load balancing. Put provider credentials, headers, connection settings, and generation defaults in `litellm_params`. Use `model_info.id` for a stable deployment ID.

| `routing_strategy` | Selection |
| --- | --- |
| `round-robin` | Rotate through available deployments, the default |
| `simple-shuffle` | Sample by `litellm_params.weight`, default 1 |
| `least-busy` | Prefer fewer active requests |
| `latency-based-routing` | Prefer lower smoothed completion latency |
| `usage-based-routing` | Prefer lower token usage relative to configured TPM |
| `cost-based-routing` | Prefer the lowest sum of input and output token rates |

- `timeout` defaults to 120 seconds per attempt and covers the response body. A caller's `signal` covers the entire operation.
- `num_retries` defaults to zero. Retries prefer fresh deployments. Repeat attempts use jittered exponential backoff or the provider's retry interval. The maximum inline wait is 60 seconds.
- Retryable failures include connection errors, timeouts, HTTP 409, 429 and server errors. A deployment enters cooldown after exceeding `allowed_fails` consecutive retryable failures, with defaults of two tolerated failures and a 60-second `cooldown_time`.
- `fallbacks: [{primary: [backup]}]` chooses another group after retry exhaustion. `context_window_fallbacks` handles context length errors. The wildcard `"*"` sets a default. Each group is visited once per request. Streaming failover ends at the first delivered chunk.
- `rpm`, `tpm` and `max_parallel_requests` control deployment capacity. Minute counters use 60-second windows and reported usage. Streams hold a concurrency slot through completion or cancellation.
- `cache_responses: true` enables a per-router LRU cache for complete chat, text, embedding and rerank results. The defaults are `cache_ttl: 60` seconds and `cache_max_entries: 256`. Each gateway key has a separate cache scope. Call `router.clearCache()` to clear entries.
- `router.stats()` returns deployment counters and latency. `onEvent` receives attempt metadata, timing, token usage and configured cost. Request content and keys stay private.

## Access and accounting

| Route | Access | Result |
| --- | --- | --- |
| `GET /health`, `/health/liveliness`, `/health/readiness` | Public | Gateway process health |
| `GET /v1/models` or `/models` | Caller | Available model groups |
| `GET /key/info` | Caller | Current policy, spend and usage |
| `POST /key/generate` | Master | New virtual key and policy |
| `POST /key/delete` | Master | Revoke the supplied `keys` array |
| `GET /spend/keys` | Master | Per-key usage and spend |
| `GET /router/stats` | Master | Per-deployment counters |

Use `general_settings.master_key` or `LITELLM_MASTER_KEY` for access management. A loopback gateway can run with open inference access. Set `general_settings.max_body_bytes` to adjust the 4 MiB request limit. Keep credentials in environment variables.

Each `virtual_keys` entry takes `key` plus optional `key_alias`, `models`, `duration`, `rpm_limit`, `tpm_limit`, `max_parallel_requests` and `max_budget`. The generation endpoint takes those policy fields and creates the key. An empty or omitted model list covers all groups. Restrictions apply to fallback groups too. Durations use `s`, `m`, `h` or `d`.

Set `model_info.input_cost_per_token` and `model_info.output_cost_per_token` on every deployment available to a budgeted key. Use consistent currency units per token. `cache_read_input_token_cost` and `cache_creation_input_token_cost` override the regular input price for those tokens. `costPerToken` breaks down charges and `completionCost` totals a response with reported usage.

Budgets are checked on admission using spend already recorded. A final request and concurrent work can push spend past the threshold. For tighter control, combine a budget with output and concurrency limits. A budgeted key pauses further admissions if a delivered response ends with missing usage. Cache hits add zero spend.

With `general_settings.database_path` and a master key, one gateway process owns a dedicated local SQLite file. It saves virtual-key digests, policies, expiration, request and token totals, spend and revocations. Configured keys remain tied to the active configuration. Rotate a revoked key to a fresh value. Minute counters, active requests, response caches and deployment health live in memory. Node.js 22 can print its built-in SQLite experimental warning when persistence is enabled.

## Error handling

SDK errors extend `LiteLLMError` and expose `status`, `code`, `retryable` and optional `retryAfterMs`. Caller cancellation propagates the signal's reason. The gateway returns JSON error objects before streaming starts and an SSE error event for interrupted streams. Provider error details stay on the server.
