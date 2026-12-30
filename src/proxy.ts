import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { randomUUID } from 'node:crypto';
import { once } from 'node:events';
import {
  BadRequestError,
  check,
  isObject,
  LiteLLMError,
  NotFoundError,
  PermissionDeniedError,
} from './errors.js';
import type { VirtualKey } from './keys.js';
import { validateProxyOptions } from './config.js';
import { paths } from './providers/openai.js';
import type { Router } from './router.js';
import type { JsonObject, Operation } from './types.js';
import { streaming, validateRequest } from './validation.js';

export type { KeyPolicy, VirtualKey } from './keys.js';
export { parseConfig, loadConfig } from './config.js';

export interface ProxyOptions {
  router: Router;
  host?: string;
  port?: number;
  master_key?: string;
  virtual_keys?: readonly VirtualKey[];
  database_path?: string;
  maxBodyBytes?: number;
}
const routes = new Map<string, Operation>();
for (const [op, path] of Object.entries(paths)) {
  routes.set('/' + path, op as Operation);
  routes.set('/v1/' + path, op as Operation);
}
routes.set('/v2/rerank', 'rerank');
const common = ['model', 'user'];
const generation = [
  'max_tokens',
  'temperature',
  'top_p',
  'stop',
  'n',
  'seed',
  'logit_bias',
  'logprobs',
  'response_format',
  'return_token_ids',
  'presence_penalty',
  'frequency_penalty',
  'stream',
  'stream_options',
];
const fields: Record<Operation, string[]> = {
  chat: [
    ...generation,
    'messages',
    'max_completion_tokens',
    'tools',
    'tool_choice',
    'parallel_tool_calls',
    'metadata',
    'store',
    'top_logprobs',
    'reasoning_effort',
    'service_tier',
    'modalities',
    'audio',
    'prediction',
    'stream_options',
    'safety_identifier',
    'prompt_cache_key',
    'verbosity',
  ],
  text: [...generation, 'prompt', 'suffix', 'echo', 'best_of'],
  embedding: ['input', 'encoding_format', 'dimensions'],
  responses: [
    'stream',
    'input',
    'instructions',
    'max_output_tokens',
    'temperature',
    'top_p',
    'previous_response_id',
    'store',
    'text',
    'tools',
    'tool_choice',
    'reasoning',
    'metadata',
    'include',
    'parallel_tool_calls',
    'truncation',
    'service_tier',
    'background',
    'max_tool_calls',
    'conversation',
    'prompt',
    'prompt_cache_key',
    'safety_identifier',
  ],
  moderation: ['input'],
  image: [
    'prompt',
    'n',
    'quality',
    'size',
    'response_format',
    'style',
    'background',
    'output_format',
    'output_compression',
    'moderation',
  ],
  rerank: ['query', 'documents', 'top_n', 'return_documents', 'max_tokens_per_doc'],
};
async function read(req: IncomingMessage, limit: number): Promise<JsonObject> {
  const chunks: Buffer[] = [];
  let length = 0;
  for await (const chunk of req.iterator({ destroyOnReturn: false })) {
    length += chunk.length;
    if (length > limit) {
      req.resume();
      throw new LiteLLMError('Request body exceeds the configured limit.', 413, 'body_too_large');
    }
    chunks.push(chunk);
  }
  let value: unknown;
  try {
    value = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(chunks)));
  } catch {
    throw new BadRequestError('Expected UTF-8 JSON.');
  }
  check(isObject(value), 'Expected a JSON object.');
  return value;
}
function json(res: ServerResponse, value: unknown, status = 200) {
  res.writeHead(status, { 'content-type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(value));
}
function requireMethod(req: IncomingMessage, res: ServerResponse, method: string) {
  if (req.method !== method) {
    res.setHeader('allow', method);
    throw new LiteLLMError('Expected ' + method + '.', 405, 'method_not_allowed');
  }
}

async function write(res: ServerResponse, data: string, signal: AbortSignal) {
  signal.throwIfAborted();
  if (!res.write(data)) await once(res, 'drain', { signal });
}
function failure(res: ServerResponse, error: unknown) {
  if (res.destroyed || res.writableEnded) return;
  const e =
    error instanceof LiteLLMError
      ? error
      : new LiteLLMError('Gateway request failed.', 500, 'internal_error');
  const payload = e.toJSON();
  if (e.upstream) payload.error.message = 'Model provider request failed (' + e.code + ').';
  if (res.headersSent) {
    res.end('data: ' + JSON.stringify(payload) + '\n\n');
  } else {
    if (e.retryAfterMs != null) res.setHeader('retry-after', String(Math.ceil(e.retryAfterMs / 1000)));
    json(res, payload, e.status);
  }
}

export async function startProxy(options: ProxyOptions) {
  const { router, host = '127.0.0.1', port = 4000, maxBodyBytes = 4 * 1024 ** 2 } = options;
  const keys = validateProxyOptions(options);
  const created = Math.floor(Date.now() / 1000);
  async function handle(req: IncomingMessage, res: ServerResponse) {
    res.setHeader('x-request-id', randomUUID());
    res.setHeader('cache-control', 'no-store');
    const path = req.url?.split('?')[0] ?? '';
    if (['/health', '/health/liveliness', '/health/readiness'].includes(path)) {
      requireMethod(req, res, 'GET');
      return json(res, { status: 'healthy' });
    }
    const account = keys.authenticate(req.headers.authorization);
    if (path === '/v1/models' || path === '/models') {
      requireMethod(req, res, 'GET');
      return json(res, {
        object: 'list',
        data: router
          .getModelList()
          .filter(account.allows)
          .map((id) => ({ id, object: 'model', created, owned_by: 'litellm-typescript' })),
      });
    }
    if (path === '/key/info') {
      requireMethod(req, res, 'GET');
      return json(res, { info: account.info() });
    }
    if (['/key/generate', '/key/delete', '/spend/keys', '/router/stats'].includes(path)) {
      if (!account.master) throw new PermissionDeniedError('A master key is required.');
      if (path === '/spend/keys' || path === '/router/stats') {
        requireMethod(req, res, 'GET');
        return json(res, path === '/spend/keys' ? keys.report() : router.stats());
      }
      requireMethod(req, res, 'POST');
      const body = await read(req, maxBodyBytes);
      return json(res, path === '/key/generate' ? keys.generate(body) : keys.delete(body.keys));
    }
    const op = routes.get(path);
    if (!op) throw new NotFoundError('Unknown endpoint.');
    requireMethod(req, res, 'POST');
    const controller = new AbortController();
    const signal = controller.signal;
    res.once('close', () => {
      if (!res.writableFinished) controller.abort();
    });
    const body = await read(req, maxBodyBytes);
    for (const key of Object.keys(body)) {
      check(common.includes(key) || fields[op].includes(key), 'Unexpected request field ' + key + '.');
      if (body[key] === null) delete body[key];
    }
    validateRequest(op, body);
    if (!account.allows(body.model))
      throw new PermissionDeniedError('Model access is restricted for this key.');
    if (!router.getModelList().includes(body.model)) throw new NotFoundError();
    const isStream = streaming(body);
    account.begin();
    try {
      const result = router.route(
        op,
        { ...body, signal },
        {
          cacheScope: account.id,
          allowModel: account.allows,
          onEvent: (event) => {
            account.record(event);
            keys.persist(account);
          },
        },
      );
      if (!isStream) {
        for await (const item of result) json(res, item);
        return;
      }
      for await (const chunk of result) {
        if (!res.headersSent)
          res.writeHead(200, {
            'content-type': 'text/event-stream; charset=utf-8',
            'x-accel-buffering': 'no',
          });
        const name =
          op === 'responses' &&
          'type' in chunk &&
          typeof chunk.type === 'string' &&
          /^[a-z0-9_.-]+$/i.test(chunk.type)
            ? 'event: ' + chunk.type + '\n'
            : '';
        await write(res, name + 'data: ' + JSON.stringify(chunk) + '\n\n', signal);
      }
      res.end(op === 'responses' ? '' : 'data: [DONE]\n\n');
    } finally {
      account.end();
    }
  }
  const server = createServer((req, res) => {
    handle(req, res).catch((error) => failure(res, error));
  });
  if (options.database_path) await keys.open(options.database_path);
  server.once('close', () => keys.close());
  try {
    server.listen(port, host);
    await once(server, 'listening');
  } catch (error) {
    keys.close();
    throw error;
  }
  const address = server.address();
  if (!address || typeof address === 'string') throw new Error('Expected TCP listener.');
  const url =
    'http://' +
    (address.family === 'IPv6' ? '[' + address.address + ']' : address.address) +
    ':' +
    address.port;
  let closing: Promise<void> | undefined;
  function close() {
    return (closing ??= new Promise<void>((resolve, reject) =>
      server.close((err) => (err ? reject(err) : resolve())),
    ));
  }
  return { url, port: address.port, server, router, close, [Symbol.asyncDispose]: close };
}
