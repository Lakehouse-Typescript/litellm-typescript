import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { existsSync } from 'node:fs';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';
import { completion, collectStream, embedding } from 'litellm-typescript';
import { fixture, answer, chunk, sse, totals } from '../test/helpers.mjs';

const messages = [{ role: 'user', content: 'Hello' }];
const tool = {
  id: 'call-1',
  type: 'function',
  function: { name: 'weather', arguments: '{"city":"Paris"}' },
};
let cleanup;
const server = await fixture(
  {
    after(fn) {
      cleanup = fn;
    },
  },
  ({ url, body }, res) => {
    if (url === '/api/chat')
      return {
        model: 'demo',
        created_at: '2026-01-01T00:00:00Z',
        message: { role: 'assistant', content: 'Hello' },
        done: true,
        done_reason: 'stop',
        prompt_eval_count: 7,
        eval_count: 3,
      };
    if (url.endsWith('/messages'))
      return {
        id: 'msg-1',
        model: 'demo',
        role: 'assistant',
        type: 'message',
        content: [{ type: 'text', text: 'Hello' }],
        stop_reason: 'end_turn',
        stop_sequence: null,
        usage: { input_tokens: 7, output_tokens: 3 },
      };
    if (url.endsWith(':generateContent'))
      return {
        candidates: [
          { index: 0, content: { role: 'model', parts: [{ text: 'Hello' }] }, finishReason: 'STOP' },
        ],
        usageMetadata: { promptTokenCount: 7, candidatesTokenCount: 3, totalTokenCount: 10 },
        modelVersion: 'demo',
      };
    if (url.endsWith('/embeddings')) {
      const data = body.input.map((_, index) => ({ object: 'embedding', index, embedding: [index, 0.5] }));
      return { object: 'list', data, model: 'vector', usage: { prompt_tokens: 4, total_tokens: 4 } };
    }
    if (body.model === 'busy') {
      res.writeHead(429, { 'content-type': 'application/json', 'retry-after': '0' });
      res.end(
        JSON.stringify({ error: { type: 'rate_limit_error', code: 'rate_limit_error', message: 'Busy' } }),
      );
      return;
    }
    if (body.stream) {
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.end(
        sse(
          chunk({ role: 'assistant', content: '' }),
          chunk('Hé'),
          chunk('llo!'),
          chunk({}, 'stop'),
          totals,
          '[DONE]',
        ),
      );
      return;
    }
    if (body.model === 'tools')
      return {
        ...answer('tools'),
        choices: [
          {
            index: 0,
            message: { role: 'assistant', content: null, tool_calls: [tool] },
            finish_reason: 'tool_calls',
          },
        ],
      };
    return answer(body.model);
  },
);
try {
  const request = {
    api_base: server.url + '/v1',
    api_key: 'fixture',
    messages,
    temperature: 0,
    max_tokens: 12,
  };
  const summarize = ({ choices, usage }) => [
    choices[0].message.content,
    choices[0].finish_reason,
    usage?.prompt_tokens,
    usage?.completion_tokens,
  ];
  const actual = {};
  for (const [provider, root] of [
    ['openai', '/v1'],
    ['anthropic', ''],
    ['gemini', '/v1beta'],
    ['ollama_chat', ''],
  ]) {
    actual[provider] = summarize(
      await completion({ ...request, model: provider + '/demo', api_base: server.url + root }),
    );
  }
  actual.stream = summarize(
    await collectStream(
      await completion({
        ...request,
        model: 'openai/demo',
        stream: true,
        stream_options: { include_usage: true },
      }),
    ),
  );
  const tools = await completion({ ...request, model: 'openai/tools' });
  actual.tool = tools.choices[0].message.tool_calls[0].function;
  actual.vectors = (
    await embedding({
      model: 'openai/vector',
      api_base: request.api_base,
      api_key: 'fixture',
      input: ['a', 'b'],
      encoding_format: 'float',
    })
  ).data.map((d) => d.embedding);
  try {
    await completion({ ...request, model: 'openai/busy' });
  } catch (error) {
    actual.error = [error.status, error.name];
  }
  const python =
    process.env.LITELLM_PYTHON ??
    (existsSync('.local/reference/bin/python') ? '.local/reference/bin/python' : 'python3');
  const { stdout } = await promisify(execFile)(
    python,
    ['-I', fileURLToPath(new URL('reference.py', import.meta.url)), server.url],
    {
      timeout: 120000,
      env: {
        PATH: process.env.PATH,
        LITELLM_LOCAL_MODEL_COST_MAP: 'True',
        LITELLM_LOG: 'ERROR',
        NO_PROXY: '127.0.0.1,localhost',
      },
    },
  );
  const expected = JSON.parse(stdout.trim().split('\n').at(-1));
  assert.deepEqual(actual, expected.results);
  console.log('Matched LiteLLM', expected.version, 'for', Object.keys(actual).join(', '));
} finally {
  cleanup();
}
