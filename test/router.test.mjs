import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  Router,
  BadRequestError,
  ContextWindowExceededError,
  NotFoundError,
  RateLimitError,
  collectStream,
  completionCost,
  costPerToken,
} from '../dist/index.js';
import {
  messages,
  chat,
  answer,
  chunk,
  totals,
  stream,
  deployment,
  json,
  mockFetch,
  usage,
} from './helpers.mjs';

const pricing = { input_cost_per_token: 0.02, output_cost_per_token: 0.04 };
const ok = ({ body }) => json(answer(body.model));
const failure = () => json({ error: { message: 'Busy' } }, 503, { 'retry-after': '0' });
function router(options = {}, handle = ok) {
  const fetch = mockFetch(handle);
  const events = [];
  const client = new Router({
    model_list: [deployment('a'), deployment('b')],
    fetch,
    onEvent: (e) => events.push(e),
    ...options,
  });
  return { client, events, fetch };
}
test('round robin rotates deployments and preserves defaults and overrides', async () => {
  const { client, fetch } = router({
    model_list: [deployment('a', 'main', { temperature: 0.9 }), deployment('b')],
  });
  assert.deepEqual(client.getModelList(), ['main']);
  for (const model of ['a', 'b', 'a'])
    assert.equal((await client.completion({ ...chat, temperature: 0 })).model, model);
  assert.equal(fetch.calls[0].body.temperature, 0);
  assert.equal(fetch.calls[0].body.api_base, undefined);
  assert.equal(client.stats()[0].successes, 2);
  assert.equal(client.stats()[0].total_tokens, 20);
  await assert.rejects(client.completion({ ...chat, model: 'other' }), NotFoundError);
  await assert.rejects(client.completion({ ...chat, api_base: 'https://example.org' }), BadRequestError);
});
test('retry chooses a fresh deployment and cooldown removes the failed one', async (t) => {
  t.mock.timers.enable({ apis: ['Date'], now: 1000 });
  const { client, fetch, events } = router(
    { num_retries: 1, allowed_fails: 0, cooldown_time: 1 },
    (r, n) => (n === 1 ? failure() : ok(r)),
  );
  assert.equal((await client.completion(chat)).model, 'b');
  assert.equal((await client.completion(chat)).model, 'b');
  assert.equal(client.stats()[0].cooldown_ms, 1000);
  t.mock.timers.tick(1000);
  assert.equal((await client.completion(chat)).model, 'a');
  assert.deepEqual(
    fetch.calls.map((c) => c.body.model),
    ['a', 'b', 'b', 'a'],
  );
  assert.deepEqual(
    events.map((e) => e.outcome),
    ['failure', 'success', 'success', 'success'],
  );
});
test('normal and context fallbacks traverse cyclic maps once and keep deployment credentials separate', async () => {
  const config = {
    model_list: [
      deployment('a', 'main', { api_key: 'test-a' }),
      deployment('b', 'small'),
      deployment('c', 'large'),
    ],
    fallbacks: [{ main: ['small'] }, { small: ['main'] }],
    context_window_fallbacks: { main: ['large'] },
  };
  const { client, fetch } = router(config, failure);
  await assert.rejects(client.completion(chat), { status: 503 });
  assert.equal(fetch.calls.length, 2);
  assert.equal(fetch.calls[1].headers.get('authorization'), null);
  const overflow = () => json({ error: { code: 'context_length_exceeded', message: 'Too long' } }, 400);
  const second = router(config, (r, n) => (n === 1 ? overflow() : ok(r)));
  assert.equal((await second.client.completion(chat)).model, 'c');
  await assert.rejects(router({}, overflow).client.completion(chat), ContextWindowExceededError);
});
test('request errors stop immediately and avoid cooldown', async () => {
  const { client, fetch } = router({ allowed_fails: 0, num_retries: 4 }, () =>
    json({ error: { message: 'bad' } }, 400),
  );
  await assert.rejects(client.completion(chat), BadRequestError);
  assert.equal(fetch.calls.length, 1);
  assert.equal(client.stats()[0].cooldown_ms, 0);
});
test('least busy holds a slot until the stream closes and releases it on early return', async () => {
  const { client, events } = router({ routing_strategy: 'least-busy' }, (r) =>
    r.body.stream ? stream(chunk('ok'), chunk({}, 'stop'), '[DONE]') : ok(r),
  );
  const first = await client.completion({ ...chat, stream: true });
  await first.next();
  assert.equal(client.stats()[0].active, 1);
  for (let i = 0; i < 3; i++) assert.equal((await client.completion(chat)).model, 'b');
  await first.return();
  assert.equal(client.stats()[0].active, 0);
  assert.equal(events.at(-1).outcome, 'cancelled');
});
test('retry stops at the first visible delta, accounting releases on failure', async () => {
  const { client, fetch } = router({ num_retries: 1 }, (_r, i) =>
    i === 1 ? failure() : stream(chunk('part'), { error: { message: 'interrupted' } }),
  );
  const result = await client.completion({ ...chat, stream: true });
  assert.equal((await result.next()).value.choices[0].delta.content, 'part');
  await assert.rejects(result.next(), /interrupted/);
  assert.equal(fetch.calls.length, 2);
  assert.deepEqual(
    client.stats().map((t) => t.active),
    [0, 0],
  );
});
test('tracks stream usage and costs even if the caller omits the usage chunk', async () => {
  const { client, fetch, events } = router({ model_list: [deployment('a', 'main', {}, pricing)] }, () =>
    stream(chunk('ok'), chunk({}, 'stop'), totals, '[DONE]'),
  );
  const result = await collectStream(await client.completion({ ...chat, stream: true }));
  assert.equal(result.usage, undefined);
  assert.equal(fetch.calls[0].body.stream_options.include_usage, true);
  assert.equal(events[0].cost, 0.26);
  assert.equal(client.stats()[0].total_tokens, 10);
  assert.equal(completionCost(answer(), pricing), 0.26);
  assert.equal(
    costPerToken(
      { ...usage, prompt_tokens_details: { cached_tokens: 2 } },
      { ...pricing, cache_read_input_token_cost: 0 },
    ).input,
    0.1,
  );
  assert.throws(() => completionCost(chunk(''), pricing), BadRequestError);
});
test('capacity, request and token limits recover independently', async (t) => {
  t.mock.timers.enable({ apis: ['Date'], now: 1000 });
  for (const params of [{ rpm: 1 }, { tpm: 10 }]) {
    const { client } = router({ model_list: [deployment('a', 'main', params)] });
    await client.completion(chat);
    await assert.rejects(client.completion(chat), RateLimitError);
    t.mock.timers.tick(60000);
    await client.completion(chat);
  }
  const { client } = router({ model_list: [deployment('a', 'main', { max_parallel_requests: 1 })] }, () =>
    stream(chunk('x'), chunk({}, 'stop')),
  );
  const first = await client.completion({ ...chat, stream: true });
  await first.next();
  await assert.rejects(client.completion(chat), RateLimitError);
  await first.return();
});
test('LRU cache isolates returned objects, observes TTL and never caches streams or errors', async (t) => {
  t.mock.timers.enable({ apis: ['Date'], now: 1000 });
  const { client, fetch, events } = router(
    { cache_responses: true, cache_max_entries: 1, cache_ttl: 1 },
    (r, n) => (n === 1 ? failure() : ok(r)),
  );
  await assert.rejects(client.completion(chat));
  (await client.completion(chat)).choices.length = 0;
  assert.equal((await client.completion({ messages, model: 'main' })).choices.length, 1);
  assert.equal(events.at(-1).outcome, 'cache_hit');
  assert.equal(fetch.calls.length, 2);
  t.mock.timers.tick(1000);
  await client.completion(chat);
  await client.completion({ ...chat, temperature: 1 });
  await client.completion(chat);
  client.clearCache();
  await client.completion(chat);
  assert.equal(fetch.calls.length, 6);
});
test('cost-aware selection and telemetry exceptions leave calls intact', async () => {
  const { client } = router({
    model_list: [deployment('a'), deployment('b', 'main', {}, pricing)],
    routing_strategy: 'cost-based-routing',
    onEvent() {
      throw new Error('log service failed');
    },
  });
  assert.equal((await client.completion(chat)).model, 'b');
});
test('rejects broken model lists and routing policies on startup', () => {
  for (const options of [
    { model_list: [] },
    { model_list: [deployment('a'), deployment('a')] },
    { fallbacks: { main: ['missing'] } },
    { routing_strategy: 'randomly' },
    { num_retries: -1 },
    { model_list: [deployment('a', 'main', { rpm: 0 })] },
    { model_list: [deployment('a', 'main', {}, { input_cost_per_token: 2 })] },
  ])
    assert.throws(() => router(options), BadRequestError);
});

test('long retry-after skips the wait and still permits the next fallback group', async () => {
  const { client, fetch } = router(
    {
      model_list: [deployment('a'), deployment('b', 'backup')],
      fallbacks: { main: ['backup'] },
      num_retries: 2,
    },
    (r, i) => (i === 1 ? json({ error: { message: 'later' } }, 429, { 'retry-after': '600' }) : ok(r)),
  );
  assert.equal((await client.completion(chat)).model, 'b');
  assert.deepEqual(
    fetch.calls.map((c) => c.body.model),
    ['a', 'b'],
  );
});
test('usage and weighted routing use deployment metrics', async (t) => {
  const byUsage = router({ routing_strategy: 'usage-based-routing' }, ({ body }) =>
    json({ ...answer(body.model), usage: { ...usage, total_tokens: body.model === 'a' ? 50 : 5 } }),
  );
  for (const expected of ['a', 'b', 'b'])
    assert.equal((await byUsage.client.completion(chat)).model, expected);
  t.mock.method(Math, 'random', () => 0.4);
  const weighted = router({
    routing_strategy: 'simple-shuffle',
    model_list: [deployment('a', 'main', { weight: 1 }), deployment('b', 'main', { weight: 5 })],
  });
  assert.equal((await weighted.client.completion(chat)).model, 'b');
});
test('backoff can be cancelled before a repeat attempt', async () => {
  const controller = new AbortController();
  const { client, fetch } = router({ model_list: [deployment('a')], num_retries: 1 }, () =>
    json({ error: { message: 'busy' } }, 429, { 'retry-after': '9' }),
  );
  const result = client.completion({ ...chat, signal: controller.signal });
  setImmediate(() => controller.abort(new Error('cancel retry')));
  await assert.rejects(result, /cancel retry/);
  assert.equal(fetch.calls.length, 1);
  assert.equal(client.stats()[0].active, 0);
});
