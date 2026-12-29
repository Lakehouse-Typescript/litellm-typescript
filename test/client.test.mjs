import assert from 'node:assert/strict';
import { test } from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import {
  BadRequestError,
  AuthenticationError,
  InvalidResponseError,
  RateLimitError,
  Timeout,
  APIConnectionError,
  completion,
  embedding,
  textCompletion,
  responses,
  moderation,
  imageGeneration,
  rerank,
  collectStream,
  streamChunkBuilder,
  batchCompletion,
} from '../dist/index.js';
import { answer, chunk, totals, stream, sse, fixture, messages, mockFetch, json } from './helpers.mjs';

import { events } from '../dist/stream.js';

const settings = { model: 'openai/demo', api_base: 'http://example.invalid/v1' };
const request = { ...settings, messages };
function split(bytes) {
  return new Response(
    new ReadableStream({
      pull(controller) {
        if (!bytes.length) return controller.close();
        controller.enqueue(bytes.subarray(0, 1));
        bytes = bytes.subarray(1);
      },
    }),
  );
}

test('SSE reads split UTF-8, CRLF, bare CR, multiline data and an unterminated final event', async () => {
  const source =
    '\uFEFF: comment\r\nevent: completion\r\ndata: ' +
    JSON.stringify(chunk('世界🚀')).replace(',"model"', ',\r\ndata:"model"') +
    '\r\n\r\ndata:' +
    JSON.stringify(chunk('!')) +
    '\r\rdata: ' +
    JSON.stringify(chunk({}, 'stop'));
  const result = await collectStream(
    await completion({ ...request, stream: true, fetch: async () => split(Buffer.from(source)) }),
  );
  assert.equal(result.choices[0].message.content, '世界🚀!');
});
test('NDJSON applies the line limit even when the delimiter arrives in the same read', async () => {
  const input = new Response(' '.repeat(16 * 1024 * 1024) + '{}\n');
  await assert.rejects(events(input, true).next(), /stream line is too large/);
  assert.equal(input.body.locked, false);
});

test('builder joins interleaved choices and tool deltas by index', () => {
  const parts = [
    chunk('Answer', null, 1),
    chunk({
      role: 'assistant',
      tool_calls: [{ index: 1, id: 'b', type: 'function', function: { name: 'time', arguments: '{}' } }],
    }),
    chunk({ tool_calls: [{ index: 0, id: 'a', function: { name: 'find', arguments: '{"a":' } }] }),
    chunk({ tool_calls: [{ index: 0, function: { name: 'One', arguments: '1}' } }] }, 'tool_calls'),
    chunk({}, 'stop', 1),
    totals,
  ];
  const result = streamChunkBuilder(parts);
  assert.deepEqual(
    result.choices[0].message.tool_calls.map((t) => t.function),
    [
      { name: 'findOne', arguments: '{"a":1}' },
      { name: 'time', arguments: '{}' },
    ],
  );
  assert.equal(result.choices[0].message.content, null);
  assert.equal(result.choices[1].message.content, 'Answer');
  assert.equal(result.usage.total_tokens, 10);
  assert.throws(() => streamChunkBuilder([]), InvalidResponseError);
});
test('malformed or truncated provider responses fail explicitly', async () => {
  for (const raw of ['not-json', '[]', '{}', '{"choices":[]}', '{"choices":[null]}']) {
    await assert.rejects(
      completion({ ...request, fetch: async () => new Response(raw) }),
      InvalidResponseError,
    );
  }
  for (const raw of [
    '',
    sse(chunk('partial')),
    sse(chunk('one'), chunk({}, 'stop', 1), '[DONE]'),
    'data: broken\n\n',
    'data: [DONE]\n\n',
  ]) {
    const output = await completion({ ...request, stream: true, fetch: async () => new Response(raw) });
    await assert.rejects(collectStream(output), InvalidResponseError);
  }
});
test('breaking a stream cancels the body and closes the request', async () => {
  let cancelled = false;
  const fetch = mockFetch(
    () =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(Buffer.from(sse(chunk('Hello'))));
          },
          cancel() {
            cancelled = true;
          },
        }),
      ),
  );
  for await (const part of await completion({ ...request, fetch, stream: true })) {
    assert.equal(part.choices[0].delta.content, 'Hello');
    break;
  }
  assert.equal(cancelled, true);
  assert.equal(fetch.calls[0].signal.aborted, true);
});
test('timeouts cover provider headers and stream bodies', async (t) => {
  const received = Promise.withResolvers();
  const endpoint = await fixture(t, ({ body }, res) => {
    if (body.stream) res.write(sse(chunk('first')));
    else received.resolve();
  });
  // Advance the deadline only after the loopback request reaches the intended phase.
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const base = { ...request, api_base: endpoint.url, timeout: 0.1 };
  const headers = assert.rejects(completion(base), Timeout);
  await received.promise;
  t.mock.timers.tick(100);
  await headers;
  const output = await completion({ ...base, stream: true });
  assert.equal((await output.next()).value.choices[0].delta.content, 'first');
  const body = assert.rejects(output.next(), Timeout);
  t.mock.timers.tick(100);
  await body;
});
test('cancellation preserves its reason and does not retry', async () => {
  const controller = new AbortController();
  const fetch = mockFetch(
    ({ signal }) =>
      new Promise((_, reject) => signal.addEventListener('abort', () => reject(signal.reason))),
  );
  const reason = new Error('cancelled by caller');
  const result = completion({ ...request, signal: controller.signal, num_retries: 2, fetch });
  controller.abort(reason);
  await assert.rejects(result, (e) => e === reason);
  await assert.rejects(completion({ ...request, signal: controller.signal, fetch }), (e) => e === reason);
  assert.equal(fetch.calls.length, 1);
});
test('retry-after, network failures and authentication map to typed errors', async () => {
  const throttled = () => json({ error: { message: 'busy' } }, 429, { 'retry-after': '0' });
  const fetch = mockFetch((_r, i) => (i === 1 ? throttled() : json(answer())));
  await completion({ ...request, num_retries: 1, fetch });
  assert.equal(fetch.calls.length, 2);
  await assert.rejects(
    completion({ ...request, fetch: async () => throttled() }),
    (e) => e instanceof RateLimitError && e.retryAfterMs === 0,
  );
  const unauthorized = mockFetch(() => json({ error: { message: 'no' } }, 401));
  await assert.rejects(
    completion({ ...request, fetch: unauthorized, num_retries: 4 }),
    AuthenticationError,
  );
  assert.equal(unauthorized.calls.length, 1);
  await assert.rejects(
    completion({
      ...request,
      fetch: async () => {
        throw new TypeError('offline');
      },
    }),
    APIConnectionError,
  );
});
test('batch preserves input order, bounds work, and can return individual errors', async () => {
  let active = 0,
    peak = 0;
  const fetch = mockFetch(async ({ body }) => {
    active++;
    peak = Math.max(peak, active);
    await sleep(body.model === 'a' ? 20 : 2);
    active--;
    return body.model === 'b' ? json({ error: { message: 'invalid' } }, 400) : json(answer(body.model));
  });
  const jobs = ['a', 'b', 'c', 'd'].map((model) => ({ ...request, model, fetch }));
  const result = await batchCompletion(jobs, { maxConcurrency: 2, returnExceptions: true });
  assert.equal(peak, 2);
  assert.deepEqual(
    result.map((r) => r.model ?? r.code),
    ['a', 'invalid_request_error', 'c', 'd'],
  );
  await assert.rejects(batchCompletion(jobs, { maxConcurrency: 0 }), BadRequestError);
  await assert.rejects(batchCompletion([jobs[1]]), BadRequestError);
  assert.deepEqual(await batchCompletion([]), []);
});
test('embeddings accept token IDs and check all returned indices', async () => {
  const data = [1, 0].map((index) => ({ object: 'embedding', index, embedding: [index, 2] }));
  const fetch = mockFetch(() => json({ model: 'demo', object: 'list', data }));
  assert.deepEqual((await embedding({ ...settings, input: [[1, 2], [3]], fetch })).data, data);
  data[1].index = 1;
  await assert.rejects(embedding({ ...settings, input: ['a', 'b'], fetch }), InvalidResponseError);
});
test('compatible APIs preserve paths, typed payloads and stream events', async () => {
  const text = {
    id: '1',
    object: 'text_completion',
    created: 1,
    model: 'demo',
    choices: [{ index: 0, text: 'Yes', finish_reason: 'stop' }],
  };
  const response = {
    object: 'response',
    id: 'r-1',
    model: 'demo',
    status: 'completed',
    output: [],
    usage: { input_tokens: 2, output_tokens: 1, total_tokens: 3 },
  };
  const fetch = mockFetch(({ url, body }) => {
    switch (url.slice(settings.api_base.length)) {
      case '/completions':
        return body.stream ? stream(text, '[DONE]') : json(text);
      case '/responses':
        return body.stream
          ? stream(
              { type: 'response.output_text.delta', delta: 'Yes' },
              { type: 'response.completed', response },
            )
          : json(response);
      case '/moderations':
        return json({ id: 'm1', model: 'demo', results: [{ flagged: false }] });
      case '/images/generations':
        return json({ created: 1, data: [{ b64_json: 'QUJD' }] });
      case '/rerank':
        return json({ results: [{ index: 1, relevance_score: 0.7 }] });
      default:
        throw new Error('unexpected endpoint');
    }
  });
  const base = { ...settings, fetch };
  assert.deepEqual(await textCompletion({ ...base, prompt: 'Hi' }), text);
  assert.deepEqual(await Array.fromAsync(await textCompletion({ ...base, prompt: 'Hi', stream: true })), [
    text,
  ]);
  assert.deepEqual(await responses({ ...base, input: 'Hi' }), response);
  const parts = await Array.fromAsync(await responses({ ...base, input: 'Hi', stream: true }));
  assert.equal(parts[0].delta, 'Yes');
  assert.equal(parts[1].response.status, 'completed');
  assert.equal((await moderation({ ...base, input: 'Hi' })).results[0].flagged, false);
  assert.equal((await imageGeneration({ ...base, prompt: 'A tree' })).data[0].b64_json, 'QUJD');
  assert.equal(
    (await rerank({ ...base, query: 'Q', documents: ['y', 'x'], top_n: 1 })).results[0].index,
    1,
  );
});
test('request validation catches invalid values before network I/O', async () => {
  const fetch = mockFetch(() => json(answer()));
  for (const invalid of [
    { model: '' },
    { model: 'anthropic/' },
    { api_base: 'file:///tmp' },
    { messages: [] },
    { messages: [{ role: 'role', content: 'bad' }] },
    { tools: [{}] },
    { tool_choice: 'required' },
    { max_tokens: -3 },
    { stream_options: { include_usage: true } },
    { extra_body: { model: 'different' } },
    { timeout: 0 },
    { num_retries: 1.5 },
  ]) {
    await assert.rejects(completion({ ...request, fetch, ...invalid }), BadRequestError);
  }
  for (const input of [[], [1, 'b'], [[]], [-1], null])
    await assert.rejects(embedding({ ...settings, fetch, input }), BadRequestError);
  assert.equal(fetch.calls.length, 0);
});

test('normalizes compatible endpoint vectors to the requested encoding', async () => {
  const vector = [1.25, -0.5];
  const base64 = Buffer.from(new Float32Array(vector).buffer).toString('base64');
  const one = (value) => async () =>
    json({ object: 'list', data: [{ object: 'embedding', index: 0, embedding: value }] });
  const query = { ...settings, input: 'item' };
  assert.equal(
    (await embedding({ ...query, encoding_format: 'base64', fetch: one(vector) })).data[0].embedding,
    base64,
  );
  assert.deepEqual((await embedding({ ...query, fetch: one(base64) })).data[0].embedding, vector);
  for (const bad of ['???', 'QQ==', [], [null]])
    await assert.rejects(embedding({ ...query, fetch: one(bad) }), InvalidResponseError);
});

test('abort interrupts a stalled custom provider body', { timeout: 5000 }, async () => {
  const controller = new AbortController();
  const started = Promise.withResolvers();
  const body = new ReadableStream({
    pull() {
      started.resolve();
    },
    cancel() {
      return new Promise(() => {});
    },
  }, { highWaterMark: 0 });
  const output = await completion({
    ...request,
    stream: true,
    signal: controller.signal,
    fetch: async () => new Response(body),
  });
  const pending = output.next();
  await started.promise;
  const reason = new Error('provider canceled');
  controller.abort(reason);
  await assert.rejects(pending, (error) => error === reason);
  assert.equal(body.locked, false);
});
