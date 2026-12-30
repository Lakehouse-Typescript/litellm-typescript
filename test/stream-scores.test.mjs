import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  collectStream,
  collectTextStream,
  completion,
  InvalidResponseError,
  streamChunkBuilder,
  textCompletion,
} from '../dist/index.js';
import { chunk, json, messages, mockFetch, stream, totals, usage } from './helpers.mjs';

const endpoint = { model: 'ollama/tiny', api_base: 'http://127.0.0.1:11434' };
const options = { stream: true, stream_options: { include_usage: true } };
const score = { token: 'a', bytes: [97], logprob: -0.75 };
const predicted = { ...score, top_logprobs: [score] };

test('Ollama chat retains scores from events that have no complete text yet', async () => {
  const rows = [...Buffer.from('🌊')].map((byte, i) => ({
    token: '�',
    bytes: [byte],
    logprob: -1 - i,
    ...(i && { top_logprobs: [score] }),
  }));
  const end = { done: true, done_reason: 'length', prompt_eval_count: 3, eval_count: rows.length };
  const fetch = mockFetch(({ body }) => {
    if (!body.stream) {
      return json({ ...end, message: { content: '🌊' }, logprobs: rows });
    }
    return new Response(
      rows
        .map((row, i) =>
          JSON.stringify({
            ...(i === rows.length - 1 ? { ...end, message: { content: '🌊' } } : { done: false }),
            logprobs: [row],
          }),
        )
        .join('\n'),
    );
  });
  const request = { ...endpoint, messages, fetch, logprobs: true, top_logprobs: 1 };
  const full = await completion(request);
  const chunks = await Array.fromAsync(await completion({ ...request, ...options }));
  const result = await collectStream(chunks);
  assert.deepEqual(result.choices, full.choices);
  assert.deepEqual(result.usage, full.usage);
  assert.equal(result.choices[0].finish_reason, 'length');
  assert.equal(chunks[0].choices[0].delta.role, 'assistant');
  assert.equal(chunks[0].choices[0].delta.content, undefined);
  const content = result.choices[0].logprobs.content;
  assert.deepEqual(content[0].top_logprobs, []);
  assert.deepEqual(content[1].top_logprobs, [score]);
  assert.equal(Buffer.from(content.flatMap((row) => row.bytes)).toString(), '🌊');
  for (const { body, url } of fetch.calls) {
    assert.equal(url, endpoint.api_base + '/api/chat');
    assert.equal(body.logprobs, true);
    assert.equal(body.top_logprobs, 1);
  }
});

test('Ollama maps text and versioned chat to the compatible routes', async () => {
  const fetch = mockFetch(({ body }) =>
    body.messages
      ? stream(chunk('yes', 'stop'), '[DONE]')
      : json({
          id: 'cmpl',
          model: 'tiny',
          object: 'text_completion',
          created: 1,
          choices: [{ index: 0, text: 'yes', finish_reason: 'stop' }],
        }),
  );
  for (const suffix of ['', '/api', '/v1/']) {
    await textCompletion({
      ...endpoint,
      api_base: endpoint.api_base + suffix,
      fetch,
      prompt: 'hello',
      logprobs: 0,
    });
    assert.equal(fetch.calls.at(-1).url, endpoint.api_base + '/v1/completions');
    assert.equal(fetch.calls.at(-1).body.logprobs, 0);
  }
  const request = { ...endpoint, api_base: endpoint.api_base + '/v1', messages, fetch, ...options };
  const result = await collectStream(await completion(request));
  assert.equal(fetch.calls.at(-1).url, endpoint.api_base + '/v1/chat/completions');
  assert.deepEqual(fetch.calls.at(-1).body.messages, messages);
  assert.equal(result.choices[0].message.content, 'yes');
});

test('chat collection keeps interleaved content and refusal scores, token IDs and explicit nulls', async () => {
  const a = chunk('a'),
    b = chunk({ refusal: 'a' }, 'stop', 1),
    c = chunk('a', 'length');
  a.prompt_token_ids = [4, 5];
  Object.assign(a.choices[0], { token_ids: [97], logprobs: { content: [predicted], refusal: null } });
  Object.assign(b.choices[0], {
    token_ids: [6],
    stop_reason: 0,
    logprobs: { content: null, refusal: [predicted] },
  });
  Object.assign(c.choices[0], { token_ids: [97], logprobs: { content: [predicted] } });
  const chunks = [a, b, c, totals],
    before = structuredClone(chunks);
  const result = streamChunkBuilder(chunks);
  assert.deepEqual(await collectStream(chunks), result);
  assert.deepEqual(chunks, before);
  assert.deepEqual(result.prompt_token_ids, [4, 5]);
  assert.deepEqual(result.choices[0].token_ids, [97, 97]);
  assert.deepEqual(result.choices[0].logprobs, { content: [predicted, predicted], refusal: null });
  assert.deepEqual(result.choices[1].logprobs, { content: null, refusal: [predicted] });
  assert.deepEqual(result.choices[1].token_ids, [6]);
  assert.equal(result.choices[1].stop_reason, 0);
});

test('text collection preserves absolute offsets across deferred text, parallel choices and usage-only events', async () => {
  const head = { id: 'cmpl', model: 'tiny', object: 'text_completion', created: 1 };
  const row = { tokens: ['a'], token_logprobs: [-0.75], top_logprobs: [{ a: -0.75 }], text_offset: [0] };
  const first = {
    index: 0,
    text: '',
    token_ids: [97],
    prompt_token_ids: [9],
    finish_reason: null,
    logprobs: row,
  };
  const second = {
    index: 1,
    text: 'x',
    token_ids: [120],
    prompt_token_ids: [9],
    finish_reason: 'stop',
    stop_reason: 'z',
    logprobs: null,
  };
  const frames = [
    { ...head, choices: [second, first] },
    {
      ...head,
      choices: [
        {
          ...first,
          prompt_token_ids: undefined,
          text: 'aa',
          logprobs: { ...row, text_offset: [1] },
          finish_reason: 'length',
        },
      ],
    },
    { ...head, choices: [], usage },
  ];
  const fetch = mockFetch(() => stream(...frames, '[DONE]'));
  const result = await collectTextStream(
    await textCompletion({ ...endpoint, ...options, fetch, prompt: 'x' }),
  );
  assert.deepEqual(result, {
    ...head,
    choices: [
      {
        ...first,
        text: 'aa',
        token_ids: [97, 97],
        finish_reason: 'length',
        logprobs: {
          tokens: ['a', 'a'],
          token_logprobs: [-0.75, -0.75],
          top_logprobs: [{ a: -0.75 }, { a: -0.75 }],
          text_offset: [0, 1],
        },
      },
      second,
    ],
    usage,
  });
  await assert.rejects(collectTextStream([frames.at(-1)]), InvalidResponseError);
});

test('malformed token scores reject instead of silently altering byte records', async () => {
  for (const row of [
    { ...score, bytes: [256] },
    { ...score, logprob: 'bad' },
    { ...score, top_logprobs: [null] },
  ]) {
    const fetch = mockFetch(() => json({ message: { content: 'a' }, logprobs: [row] }));
    await assert.rejects(
      completion({ ...endpoint, messages, fetch, logprobs: true }),
      InvalidResponseError,
    );
  }
  await assert.rejects(
    collectTextStream([{ choices: [{ index: 0, text: '', logprobs: { tokens: 'bad' } }] }]),
    InvalidResponseError,
  );
});

test('native Ollama preserves boundaries between text parts', async () => {
  const fetch = mockFetch(() => json({ message: { content: 'ok' }, done: true }));
  const parts = ['first', 'second'].map((text) => ({ type: 'text', text }));
  const messages = [{ role: 'developer', content: parts }];
  await completion({ ...endpoint, messages, fetch });
  assert.deepEqual(fetch.calls[0].body.messages, [{ role: 'system', content: 'first\nsecond' }]);
});

test('chat collection checks roles and tool kinds on compatible SDK chunks', async () => {
  const custom = chunk({ tool_calls: [{ index: 0, type: 'custom' }] }, 'tool_calls');
  await assert.rejects(collectStream([custom]), InvalidResponseError);
  await assert.rejects(
    collectStream([chunk({ role: 'user', content: 'hello' }, 'stop')]),
    InvalidResponseError,
  );
});
