import { test } from 'node:test';
import assert from 'node:assert/strict';
import { OpenAI } from 'openai';
import { createOpenAICompatible } from '@ai-sdk/openai-compatible';
import { generateText, streamText, embedMany } from 'ai';
import { Router, startProxy, parseConfig, BadRequestError } from '../dist/index.js';
import { fixture, deployment, answer, chat, messages, totals, chunk, sse } from './helpers.mjs';

const master = 'local-master';
const price = { input_cost_per_token: 0.01, output_cost_per_token: 0.02 };
async function setup(
  t,
  { settings = {}, options = {}, handler, params = {}, pricing = price, basePath = '/v1' } = {},
) {
  const upstream = await fixture(
    t,
    handler ??
      (({ body }, res) => {
        if (body.input) {
          const data = body.input.map((v, index) => ({
            index,
            object: 'embedding',
            embedding:
              body.encoding_format === 'base64'
                ? Buffer.from(new Float32Array([1, 2]).buffer).toString('base64')
                : [1, 2],
          }));
          return { object: 'list', data, model: body.model, usage: { prompt_tokens: 2, total_tokens: 2 } };
        }
        if (body.stream) {
          res.writeHead(200, { 'content-type': 'text/event-stream' });
          res.end(sse(chunk({ role: 'assistant' }), chunk('Hello'), chunk({}, 'stop'), totals, '[DONE]'));
          return;
        }
        return answer(body.model);
      }),
  );
  const router = new Router({
    model_list: ['main', 'other'].map((name) =>
      deployment(
        name + '-actual',
        name,
        { api_base: upstream.url + basePath, api_key: 'private-upstream', ...params },
        pricing,
      ),
    ),
    ...settings,
  });
  const gateway = await startProxy({ port: 0, router, master_key: master, ...options });
  t.after(() => gateway.close());
  const request = (path, body, key = master, opts = {}) =>
    fetch(gateway.url + path, {
      headers: { ...(key && { authorization: 'Bearer ' + key }), 'content-type': 'application/json' },
      method: body === undefined ? 'GET' : 'POST',
      body: body === undefined ? undefined : JSON.stringify(body),
      ...opts,
    });
  return {
    ...gateway,
    request,
    upstream,
    client: { apiKey: master, baseURL: gateway.url + '/v1', maxRetries: 0 },
  };
}

test('official Node client reads models, complete replies, streams and base64 embeddings', async (t) => {
  const { client, upstream, router } = await setup(t);
  const sdk = new OpenAI(client);
  assert.deepEqual(
    (await sdk.models.list()).data.map((m) => m.id),
    ['main', 'other'],
  );
  assert.equal((await sdk.chat.completions.create(chat)).choices[0].message.content, 'Hello');
  const parts = await Array.fromAsync(
    await sdk.chat.completions.create({ ...chat, stream: true, stream_options: { include_usage: true } }),
  );
  assert.equal(parts[1].choices[0].delta.content, 'Hello');
  assert.equal(parts.at(-1).usage.total_tokens, 10);
  assert.deepEqual(
    (await sdk.embeddings.create({ model: 'main', input: ['a', 'b'] })).data.map((d) => d.embedding),
    [
      [1, 2],
      [1, 2],
    ],
  );
  assert.equal(upstream.calls[0].url, '/v1/chat/completions');
  assert.equal(upstream.calls[0].headers.authorization, 'Bearer private-upstream');
  assert.equal(upstream.calls[0].body.model, 'main-actual');
  assert.equal(router.stats()[0].total_tokens, 22);
});
test('AI SDK completes, streams and embeds through the public HTTP interface', async (t) => {
  const { client } = await setup(t);
  const api = createOpenAICompatible({ ...client, name: 'local', includeUsage: true });
  const input = { model: api('main'), prompt: 'Hello', maxRetries: 0 };
  assert.equal((await generateText(input)).text, 'Hello');
  const result = streamText(input);
  assert.equal(await result.text, 'Hello');
  assert.equal((await result.usage).totalTokens, 10);
  assert.deepEqual(
    (await embedMany({ model: api.embeddingModel('main'), values: ['a', 'b'], maxRetries: 0 })).embeddings,
    [
      [1, 2],
      [1, 2],
    ],
  );
});
test('health is public, discovery and requests respect scoped keys and budgets', async (t) => {
  const { request, upstream } = await setup(t);
  assert.equal((await request('/health', undefined, '')).status, 200);
  assert.equal((await request('/models', undefined, '')).status, 401);
  assert.equal((await request('/v1/models', undefined, 'invalid')).status, 401);
  const { key } = await (
    await request('/key/generate', { key_alias: 'demo', models: ['main'], max_budget: 0.1, duration: '1h' })
  ).json();
  assert.match(key, /^sk-/);
  assert.deepEqual(
    (await (await request('/models', undefined, key)).json()).data.map((m) => m.id),
    ['main'],
  );
  assert.equal((await request('/key/generate', {}, key)).status, 403);
  assert.equal((await request('/router/stats', undefined, key)).status, 403);
  assert.equal((await request('/chat/completions', { ...chat, model: 'other' }, key)).status, 403);
  assert.equal((await request('/v1/chat/completions', chat, key)).status, 200);
  assert.equal((await request('/chat/completions', chat, key)).status, 403);
  assert.equal(upstream.calls.length, 1);
  const info = (await (await request('/key/info', undefined, key)).json()).info;
  assert.equal(info.spend, 0.13);
  assert.equal(info.total_tokens, 10);
  assert.equal(info.active, 0);
  const report = await (await request('/spend/keys')).json();
  assert.deepEqual(report, [info]);
  for (const secret of [key, master, 'private-upstream'])
    assert.ok(!JSON.stringify(report).includes(secret));
  assert.equal((await (await request('/key/delete', { keys: [key, master] })).json()).deleted_keys, 1);
  assert.equal((await request('/models', undefined, key)).status, 401);
  assert.equal((await request('/models')).status, 200);
});
test('scoped accounts partition cache hits and obey request and token limits', async (t) => {
  const { request, upstream } = await setup(t, {
    options: {
      virtual_keys: [
        { key: 'first', rpm_limit: 2 },
        { key: 'second', tpm_limit: 10 },
      ],
    },
    settings: { cache_responses: true },
  });
  for (const [key, status] of [
    ['first', 200],
    ['first', 200],
    ['first', 429],
    ['second', 200],
    ['second', 429],
  ]) {
    assert.equal((await request('/chat/completions', chat, key)).status, status);
  }
  assert.equal(upstream.calls.length, 2);
  assert.equal((await (await request('/key/info', undefined, 'first')).json()).info.spend, 0.13);
});
test('gateway rejects invalid inputs and route overrides before contacting a provider', async (t) => {
  const { request, upstream } = await setup(t, { options: { maxBodyBytes: 256 } });
  for (const body of [
    null,
    [],
    {},
    { messages },
    { ...chat, messages: [null] },
    { ...chat, messages: [] },
    { ...chat, stream: 'true' },
    ...['api_key', 'api_base', 'num_retries', 'extra_headers', 'signal', 'fetch', 'extra_body'].map(
      (field) => ({ ...chat, [field]: 'invalid' }),
    ),
  ]) {
    assert.equal((await request('/v1/chat/completions', body)).status, 400);
  }
  assert.equal((await request('/v1/chat/completions', chat, master, { body: '{' })).status, 400);
  assert.equal((await request('/chat/completions', { ...chat, model: 'missing' })).status, 404);
  assert.equal((await request('/chat/completions', { ...chat, model: 'a'.repeat(900) })).status, 413);
  assert.equal((await request('/models', {})).status, 405);
  assert.equal((await request('/chat/completions')).status, 405);
  assert.equal((await request('/other')).status, 404);
  assert.equal(upstream.calls.length, 0);
});
test('provider error responses preserve status and retry-after while keeping details private', async (t) => {
  const { request } = await setup(t, {
    handler: (_req, res) => {
      res.writeHead(429, { 'retry-after': '3' });
      res.end(JSON.stringify({ error: { message: 'private-upstream' } }));
    },
  });
  const result = await request('/chat/completions', { ...chat, stream: true });
  assert.equal(result.status, 429);
  assert.equal(result.headers.get('retry-after'), '3');
  assert.ok(result.headers.get('x-request-id'));
  assert.doesNotMatch(await result.text(), /private-upstream/);
});
test('midstream failure produces an SSE error and closes without a success sentinel', async (t) => {
  const { request } = await setup(t, {
    handler: (_req, res) => res.end(sse(chunk('a'), { error: { message: 'private-upstream' } })),
  });
  const result = await request('/v1/chat/completions', { ...chat, stream: true });
  const body = await result.text();
  assert.match(body, /"error"/);
  assert.doesNotMatch(body, /DONE|private-upstream/);
});
test('client disconnect closes the provider stream and releases concurrency', async (t) => {
  const closed = Promise.withResolvers();
  const { request, router } = await setup(t, {
    handler: (_req, res) => {
      res.on('close', () => closed.resolve());
      res.write(sse(chunk('a')));
    },
  });
  const controller = new AbortController();
  const result = await request('/chat/completions', { ...chat, stream: true }, master, {
    signal: controller.signal,
  });
  assert.equal(result.status, 200);
  controller.abort();
  await Promise.race([
    closed.promise,
    new Promise((_, reject) => setTimeout(() => reject(new Error('stream stayed open')), 2000).unref()),
  ]);
  assert.equal(router.stats()[0].active, 0);
  assert.equal(router.stats()[0].cancelled, 1);
});
test('a budgeted key requires prices, admin endpoints require a master, and public binds require keys', async (t) => {
  const { request, router } = await setup(t, { pricing: {} });
  assert.equal((await request('/key/generate', { max_budget: 1 })).status, 400);
  await assert.rejects(startProxy({ router, host: '0.0.0.0', port: 0 }), BadRequestError);
  await assert.rejects(startProxy({ router, master_key: '', port: 0 }), BadRequestError);
  const local = await startProxy({ router, port: 0 });
  t.after(() => local.close());
  assert.equal((await fetch(local.url + '/spend/keys')).status, 403);
});
test('YAML and JSON configuration map explicit environment references', async (t) => {
  const env = { UPSTREAM: 'upstream-key', MASTER: 'master-key' };
  const config = parseConfig(
    `model_list:
  - model_name: main
    litellm_params:
      model: openai/chat
      api_key: os.environ/UPSTREAM
router_settings:
  routing_strategy: least-busy
general_settings:
  master_key: os.environ/MASTER
`,
    env,
  );
  assert.deepEqual(config.router.getModelList(), ['main']);
  assert.equal(config.master_key, env.MASTER);
  assert.equal(env.UPSTREAM, 'upstream-key');
  const gateway = await startProxy({ ...config, port: 0 });
  t.after(() => gateway.close());
  assert.equal((await fetch(gateway.url + '/models')).status, 401);
  for (const invalid of [
    'bad: [',
    'model_list: []',
    'model_list: os.environ/MISSING',
    'model_list: []\nthing: true',
    'model_list: [{model_name: t, litellm_params: {model: x, api_base: "file:///tmp"}}]',
  ])
    assert.throws(() => parseConfig(invalid, {}), BadRequestError);
});

test('budgeted keys suspend further requests when native provider usage is missing', async (t) => {
  const { request } = await setup(t, {
    basePath: '/api',
    params: { model: 'ollama_chat/model' },
    handler: () => ({ message: { role: 'assistant', content: 'hello' }, done: true }),
  });
  const { key } = await (await request('/key/generate', { max_budget: 1 })).json();
  const response = await (await request('/chat/completions', chat, key)).json();
  assert.equal(response.choices[0].message.content, 'hello');
  assert.equal(response.usage, undefined);
  assert.equal((await (await request('/key/info', undefined, key)).json()).info.unmetered, 1);
  assert.equal((await request('/chat/completions', chat, key)).status, 403);
});
test('fallback routing honors the virtual key scope', async (t) => {
  const { request, upstream } = await setup(t, {
    settings: { fallbacks: { main: ['other'] } },
    handler: ({ body }, res) => {
      if (body.model === 'main-actual') {
        res.writeHead(503);
        res.end();
        return;
      }
      return answer(body.model);
    },
  });
  const { key } = await (await request('/key/generate', { models: ['main'] })).json();
  assert.equal((await request('/chat/completions', chat, key)).status, 503);
  assert.equal(upstream.calls.length, 1);
  assert.equal((await request('/chat/completions', chat)).status, 200);
  assert.equal(upstream.calls.length, 3);
});
test('explicit null credentials are rejected during startup validation', () => {
  assert.throws(
    () =>
      parseConfig(
        'model_list: [{model_name: test, litellm_params: {model: ollama/model}}]\ngeneral_settings: {master_key: null}',
        {},
      ),
    BadRequestError,
  );
});

test('the Node client consumes text and Responses events through the same gateway', async (t) => {
  const response = {
    id: 'r1',
    object: 'response',
    model: 'demo',
    status: 'completed',
    output: [
      {
        id: 'm1',
        type: 'message',
        role: 'assistant',
        status: 'completed',
        content: [{ type: 'output_text', text: 'Hello', annotations: [] }],
      },
    ],
    usage: { input_tokens: 3, output_tokens: 2, total_tokens: 5 },
  };
  const { client, router } = await setup(t, {
    handler: ({ url, body }, res) => {
      if (url === '/v1/completions')
        return {
          object: 'text_completion',
          id: 'c1',
          model: 'demo',
          created: 1,
          choices: [{ index: 0, text: 'Hello', finish_reason: 'stop' }],
        };
      if (url !== '/v1/responses') {
        res.writeHead(404);
        res.end();
        return;
      }
      if (body.stream) {
        res.writeHead(200, { 'content-type': 'text/event-stream' });
        res.end(
          sse(
            {
              type: 'response.output_text.delta',
              delta: 'Hello',
              output_index: 0,
              content_index: 0,
              item_id: 'm1',
              sequence_number: 1,
            },
            { type: 'response.completed', response, sequence_number: 2 },
          ),
        );
        return;
      }
      return response;
    },
  });
  const sdk = new OpenAI(client);
  assert.equal((await sdk.completions.create({ model: 'main', prompt: 'hello' })).choices[0].text, 'Hello');
  assert.equal((await sdk.responses.create({ model: 'main', input: 'hello' })).output_text, 'Hello');
  const output = await sdk.responses.create({ model: 'main', input: 'hello', stream: true });
  const parts = await Array.fromAsync(output);
  assert.equal(parts[0].delta, 'Hello');
  assert.equal(parts[1].response.status, 'completed');
  assert.equal(router.stats()[0].total_tokens, 10);
});

test('gateway forwards structured text requests and vLLM token IDs', async (t) => {
  const { request, upstream } = await setup(t, {
    handler: ({ body }) =>
      body.messages
        ? answer(body.model)
        : {
            id: 'cmpl',
            model: body.model,
            object: 'text_completion',
            created: 1,
            choices: [{ index: 0, text: '[]', token_ids: [91, 93], finish_reason: 'stop' }],
            usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 },
          },
  });
  const response_format = { type: 'json_schema', json_schema: { name: 'items', schema: { const: [] } } };
  const text = { model: 'main', prompt: 'hi', return_token_ids: true, response_format, logprobs: 1 };
  const result = await (await request('/v1/completions', text)).json();
  assert.deepEqual(result.choices[0].token_ids, [91, 93]);
  assert.deepEqual(upstream.calls[0].body.response_format, response_format);
  assert.equal(upstream.calls[0].body.return_token_ids, true);
  assert.equal((await request('/v1/chat/completions', { ...chat, return_token_ids: true })).status, 200);
  assert.equal(upstream.calls[1].body.return_token_ids, true);
  assert.equal((await request('/v1/completions', { ...text, return_token_ids: 'bad' })).status, 400);
  assert.equal(
    (await request('/v1/completions', { ...text, response_format: { type: 'bad' } })).status,
    400,
  );
  assert.equal(upstream.calls.length, 2);
});
