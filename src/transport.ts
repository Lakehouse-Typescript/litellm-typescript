import { setTimeout as delay } from 'node:timers/promises';
import { APIConnectionError, check, LiteLLMError, providerError, Timeout } from './errors.js';
import { events, parseRecord } from './stream.js';
import { streaming } from './validation.js';
import type { CompletionRequest, EmbeddingRequest, ModelRequest, ModelResult, Operation } from './types.js';
import { anthropic } from './providers/anthropic.js';
import { gemini, geminiEmbedding } from './providers/gemini.js';
import { ollama, ollamaEmbedding } from './providers/ollama.js';
import { openAI } from './providers/openai.js';
import type { Plan } from './providers/common.js';
import { endpoints, type Provider, getLLMProvider, endpoint } from './provider-endpoint.js';
export { type Provider, getLLMProvider } from './provider-endpoint.js';

export const providers = Object.freeze(Object.keys(endpoints) as Provider[]);

function prepare(op: Operation, req: ModelRequest, provider: Provider, model: string, root: string): Plan {
  if (provider === 'ollama') {
    const versioned = root.endsWith('/v1');
    // Text completions and pretokenized embeddings use the compatible endpoint.
    const tokenInput =
      op === 'embedding' && 'input' in req && Array.isArray(req.input) && typeof req.input[0] !== 'string';
    if (op === 'text' || tokenInput || (versioned && (op === 'chat' || op === 'embedding'))) {
      const plan = openAI(op, model, req);
      if (!versioned) plan.path = 'v1/' + plan.path;
      return plan;
    }
  }
  if (provider === 'ollama' || provider === 'gemini' || provider === 'anthropic') {
    if (op === 'embedding' && provider !== 'anthropic') {
      return (provider === 'ollama' ? ollamaEmbedding : geminiEmbedding)(model, req as EmbeddingRequest);
    }
    check(op === 'chat', provider + ' supports a different operation. Select an endpoint for ' + op + '.');
    const chat = req as CompletionRequest;
    check(provider === 'gemini' || (chat.n ?? 1) === 1, 'This provider supports one choice.');
    return { ollama, gemini, anthropic }[provider](model, chat);
  }
  const version =
    provider === 'azure' && !root.endsWith('/openai/v1')
      ? (req.api_version ?? process.env.AZURE_API_VERSION ?? '2024-10-21')
      : undefined;
  return openAI(op, model, req, version);
}
function retryAfter(response: Response) {
  const ms = response.headers.get('retry-after-ms');
  if (ms && Number.isFinite(+ms) && +ms >= 0) return +ms;
  const after = response.headers.get('retry-after');
  if (!after) return;
  if (Number.isFinite(+after)) return Math.max(0, +after * 1000);
  const date = Date.parse(after);
  if (Number.isFinite(date)) return Math.max(0, date - Date.now());
}

export async function* attempt(op: Operation, req: ModelRequest): AsyncGenerator<ModelResult> {
  req.signal?.throwIfAborted();
  const { provider, model } = getLLMProvider(req.model, req.custom_llm_provider);
  const { root, apiKey } = endpoint(provider, req);
  const plan = prepare(op, req, provider, model, root);
  const headers = new Headers({ 'content-type': 'application/json', ...plan.headers });
  if (apiKey) {
    if (provider === 'anthropic') headers.set('x-api-key', apiKey);
    else if (provider === 'gemini') headers.set('x-goog-api-key', apiKey);
    else if (provider === 'azure') headers.set('api-key', apiKey);
    else headers.set('authorization', 'Bearer ' + apiKey);
  }
  for (const [k, v] of Object.entries(req.extra_headers ?? {})) headers.set(k, v);
  const extra = req.extra_body ?? {};
  check(
    !Object.hasOwn(extra, 'model') && !Object.hasOwn(extra, 'stream'),
    'Set model and stream on the request.',
  );
  const body = JSON.stringify({ ...plan.body, ...extra });
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(new Timeout()), Math.ceil((req.timeout ?? 120) * 1000));
  const signal = req.signal ? AbortSignal.any([controller.signal, req.signal]) : controller.signal;
  try {
    const res = await (req.fetch ?? globalThis.fetch)(root + '/' + plan.path, {
      method: 'POST',
      headers,
      body,
      signal,
      redirect: 'error',
    });
    if (!res.ok) {
      const raw = await res.text();
      let detail: unknown;
      try {
        detail = JSON.parse(raw);
      } catch {
        detail = raw;
      }
      throw providerError(res.status, detail, retryAfter(res));
    }
    if (streaming(req) && plan.stream) {
      for await (const item of plan.stream(events(res, plan.ndjson, signal))) {
        signal.throwIfAborted();
        yield item;
      }
      signal.throwIfAborted();
    } else {
      const result = plan.parse(parseRecord(await res.text()));
      signal.throwIfAborted();
      clearTimeout(timer);
      yield result;
    }
  } catch (error) {
    signal.throwIfAborted();
    if (error instanceof LiteLLMError) {
      error.upstream = true;
      throw error;
    }
    throw new APIConnectionError();
  } finally {
    clearTimeout(timer);
    controller.abort();
  }
}

export async function backoff(error: LiteLLMError, retry: number, signal?: AbortSignal) {
  const wait = error.retryAfterMs ?? Math.min(10000, 250 * 2 ** retry) * (0.75 + Math.random() * 0.25);
  if (wait > 60000) return false;
  if (wait > 0)
    await delay(wait, undefined, { signal }).catch((err) => {
      signal?.throwIfAborted();
      throw err;
    });
  signal?.throwIfAborted();
  return true;
}
