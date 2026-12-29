import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  completion,
  embedding,
  collectStream,
  getLLMProvider,
  BadRequestError,
  InvalidResponseError,
  LiteLLM,
} from '../dist/index.js';
import { chat, answer, messages, mockFetch, json, stream, fixture } from './helpers.mjs';

const api_key = 'provider-key';
const image = 'data:image/png;base64,QUJD';
const tools = [
  {
    type: 'function',
    function: {
      name: 'stock',
      description: 'Look up stock',
      parameters: { type: 'object', properties: { sku: { type: 'string' } }, required: ['sku'] },
    },
  },
];
const call = { id: 'use-1', type: 'function', function: { name: 'stock', arguments: '{"sku":"A"}' } };
const history = [
  { role: 'system', content: 'Help the user.' },
  {
    role: 'user',
    content: [
      { type: 'text', text: 'Identify this item.' },
      { type: 'image_url', image_url: { url: image } },
    ],
  },
  { role: 'assistant', content: null, tool_calls: [call] },
  { role: 'tool', tool_call_id: call.id, content: '{"count":3}' },
];
const response_format = {
  type: 'json_schema',
  json_schema: { name: 'result', schema: { type: 'object', properties: { ok: { type: 'boolean' } } } },
};
const common = {
  messages: history,
  tools,
  max_tokens: 72,
  tool_choice: { type: 'function', function: { name: 'stock' } },
  api_key,
  temperature: 0,
  stop: 'end',
};
const withUsage = { stream: true, stream_options: { include_usage: true } };
test('provider resolution retains nested IDs and allows explicit provider selection', () => {
  for (const [id, provider, model] of [
    ['openai/org/model', 'openai', 'org/model'],
    ['ollama_chat/m:1', 'ollama', 'm:1'],
    ['vllm/model', 'hosted_vllm', 'model'],
    ['claude-demo', 'anthropic', 'claude-demo'],
    ['gemini-demo', 'gemini', 'gemini-demo'],
    ['my-alias', 'openai', 'my-alias'],
  ]) {
    assert.deepEqual(getLLMProvider(id), { provider, model });
  }
  assert.deepEqual(getLLMProvider('org/model', 'openai'), { provider: 'openai', model: 'org/model' });
  for (const bad of ['unknown/a', 'openai/', 'toString/a', '/x', '  '])
    assert.throws(() => getLLMProvider(bad), BadRequestError);
});
test('OpenAI-compatible upstream receives only inference fields and deployment headers', async (t) => {
  const server = await fixture(t, ({ body }) => answer(body.model));
  const client = new LiteLLM({
    api_base: server.url + '/v1/',
    api_key,
    timeout: 5,
    extra_headers: { 'x-trace': 'test' },
  });
  const result = await client.chat.completions.create({
    ...common,
    model: 'openai/org/model',
    response_format,
    extra_body: { top_k: 14 },
    signal: new AbortController().signal,
  });
  assert.equal(result.model, 'org/model');
  const { body, headers, url } = server.calls[0];
  assert.equal(url, '/v1/chat/completions');
  assert.equal(headers.authorization, 'Bearer ' + api_key);
  assert.equal(headers['x-trace'], 'test');
  assert.deepEqual(body.messages, history);
  assert.equal(body.temperature, 0);
  assert.equal(body.top_k, 14);
  assert.deepEqual(body.response_format, response_format);
  for (const k of ['signal', 'extra_body', 'api_key', 'api_base', 'extra_headers', 'timeout'])
    assert.ok(!(k in body));
});
test('custom endpoints receive only explicitly assigned keys', async (t) => {
  const prior = process.env.OPENAI_API_KEY;
  process.env.OPENAI_API_KEY = 'env-key';
  t.after(() => {
    if (prior == null) delete process.env.OPENAI_API_KEY;
    else process.env.OPENAI_API_KEY = prior;
  });
  const fetch = mockFetch(() => json(answer()));
  await completion({ ...chat, fetch, api_base: 'https://custom.example/v1' });
  assert.equal(fetch.calls[0].headers.has('authorization'), false);
});
test('Azure deployment paths, versions and key headers use the Azure protocol', async () => {
  const fetch = mockFetch(() => json(answer()));
  const request = {
    ...chat,
    model: 'azure/blue east',
    api_base: 'https://test.example/',
    api_key,
    api_version: '2024-10-21',
    fetch,
  };
  await completion(request);
  assert.equal(
    fetch.calls[0].url,
    'https://test.example/openai/deployments/blue%20east/chat/completions?api-version=2024-10-21',
  );
  assert.equal(fetch.calls[0].headers.get('api-key'), api_key);
  assert.equal(fetch.calls[0].headers.has('authorization'), false);
  await completion({ ...request, api_base: 'https://test.example/openai/v1' });
  assert.equal(fetch.calls[1].url, 'https://test.example/openai/v1/chat/completions');
});
test('Anthropic maps images, tools, system instructions, structured output and cache charges', async () => {
  const fetch = mockFetch(() =>
    json({
      id: 'msg',
      content: [
        { type: 'thinking', thinking: 'reason' },
        { type: 'text', text: 'Found' },
        { type: 'tool_use', id: call.id, name: 'stock', input: { sku: 'A' } },
      ],
      stop_reason: 'tool_use',
      usage: {
        input_tokens: 4,
        cache_read_input_tokens: 2,
        cache_creation_input_tokens: 1,
        output_tokens: 3,
      },
    }),
  );
  const result = await completion({
    ...common,
    model: 'anthropic/test',
    parallel_tool_calls: false,
    fetch,
    response_format,
  });
  const { url, headers, body } = fetch.calls[0];
  assert.ok(url.endsWith('/v1/messages'));
  assert.equal(headers.get('x-api-key'), api_key);
  assert.equal(headers.get('anthropic-version'), '2023-06-01');
  assert.equal(body.system[0].text, history[0].content);
  assert.deepEqual(body.messages[0].content[1].source, {
    type: 'base64',
    media_type: 'image/png',
    data: 'QUJD',
  });
  assert.deepEqual(body.messages[1].content[0].input, { sku: 'A' });
  assert.equal(body.messages[2].content[0].tool_use_id, call.id);
  assert.deepEqual(body.tools[0].input_schema, tools[0].function.parameters);
  assert.deepEqual(body.tool_choice, { type: 'tool', name: 'stock', disable_parallel_tool_use: true });
  assert.deepEqual(body.stop_sequences, ['end']);
  assert.equal(body.max_tokens, 72);
  assert.deepEqual(body.output_config.format.schema, response_format.json_schema.schema);
  assert.equal(result.choices[0].finish_reason, 'tool_calls');
  assert.deepEqual(result.choices[0].message, {
    role: 'assistant',
    content: 'Found',
    reasoning_content: 'reason',
    tool_calls: [call],
  });
  assert.equal(result.usage.total_tokens, 10);
  assert.deepEqual(result.usage.prompt_tokens_details, { cached_tokens: 2, cache_creation_tokens: 1 });
});
test('Anthropic streaming preserves per-tool indexes, empty inputs and cumulative usage', async () => {
  const fetch = mockFetch(() =>
    stream(
      { type: 'message_start', message: { id: 'msg', usage: { input_tokens: 7, output_tokens: 1 } } },
      { type: 'ping' },
      { type: 'content_block_delta', index: 0, delta: { type: 'thinking_delta', thinking: 'why' } },
      { type: 'content_block_delta', index: 1, delta: { type: 'text_delta', text: 'yes' } },
      {
        type: 'content_block_start',
        index: 2,
        content_block: { type: 'tool_use', id: call.id, name: 'stock', input: {} },
      },
      {
        type: 'content_block_delta',
        index: 2,
        delta: { type: 'input_json_delta', partial_json: '{"sku":' },
      },
      { type: 'content_block_delta', index: 2, delta: { type: 'input_json_delta', partial_json: '"A"}' } },
      { type: 'content_block_stop', index: 2 },
      {
        type: 'content_block_start',
        index: 3,
        content_block: { type: 'tool_use', id: 'second', name: 'time', input: {} },
      },
      { type: 'content_block_stop', index: 3 },
      { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 3 } },
      { type: 'message_stop' },
    ),
  );
  const result = await collectStream(
    await completion({ ...common, ...withUsage, model: 'anthropic/demo', fetch }),
  );
  assert.equal(result.id, 'msg');
  assert.equal(result.usage.total_tokens, 10);
  const msg = result.choices[0].message;
  assert.equal(msg.content, 'yes');
  assert.equal(msg.reasoning_content, 'why');
  assert.deepEqual(msg.tool_calls[0], call);
  assert.equal(msg.tool_calls[1].function.arguments, '{}');
});
test('Gemini tool turns preserve thought signatures, JSON tool results and generation controls', async () => {
  const fetch = mockFetch(() =>
    json({
      responseId: 'r',
      candidates: [
        {
          content: {
            parts: [
              { text: 'Looking' },
              {
                functionCall: { id: call.id, name: 'stock', args: { sku: 'A' } },
                thoughtSignature: 'opaque',
              },
            ],
          },
          finishReason: 'STOP',
        },
      ],
      usageMetadata: {
        promptTokenCount: 7,
        candidatesTokenCount: 2,
        thoughtsTokenCount: 1,
        totalTokenCount: 10,
      },
    }),
  );
  const result = await completion({ ...common, model: 'gemini/test', fetch, response_format });
  const { body, url, headers } = fetch.calls[0];
  assert.ok(url.endsWith('/v1beta/models/test:generateContent'));
  assert.equal(headers.get('x-goog-api-key'), api_key);
  assert.equal(body.systemInstruction.parts[0].text, history[0].content);
  assert.deepEqual(body.contents[0].parts[1].inlineData, { mimeType: 'image/png', data: 'QUJD' });
  assert.equal(body.contents[1].role, 'model');
  assert.deepEqual(body.contents[2].parts[0].functionResponse, {
    id: call.id,
    name: 'stock',
    response: { count: 3 },
  });
  assert.equal(body.generationConfig.maxOutputTokens, 72);
  assert.deepEqual(body.generationConfig.responseJsonSchema, response_format.json_schema.schema);
  assert.equal(body.toolConfig.functionCallingConfig.mode, 'ANY');
  assert.equal(result.usage.completion_tokens, 3);
  assert.equal(result.choices[0].finish_reason, 'tool_calls');
  assert.equal(result.choices[0].message.tool_calls[0].thought_signature, 'opaque');
  await completion({
    model: 'gemini/test',
    fetch,
    api_key,
    messages: [...messages, result.choices[0].message, history.at(-1)],
  });
  assert.equal(fetch.calls[1].body.contents[1].parts[1].thoughtSignature, 'opaque');
});
test('Gemini streaming supports multiple candidates, usage-only events and blocked prompts', async () => {
  const fetch = mockFetch((_req, n) =>
    n === 1
      ? stream(
          {
            candidates: [
              { index: 1, content: { parts: [{ text: 'B' }] } },
              { index: 0, content: { parts: [{ text: 'A' }] } },
            ],
          },
          {
            candidates: [
              { index: 0, finishReason: 'STOP' },
              { index: 1, finishReason: 'MAX_TOKENS' },
            ],
          },
          { usageMetadata: { promptTokenCount: 3, candidatesTokenCount: 2 } },
        )
      : json({ promptFeedback: { blockReason: 'SAFETY' } }),
  );
  const req = { messages, model: 'gemini/test', api_key, fetch };
  const full = await collectStream(await completion({ ...req, ...withUsage, n: 2 }));
  assert.ok(fetch.calls[0].url.endsWith(':streamGenerateContent?alt=sse'));
  assert.deepEqual(
    full.choices.map((c) => [c.message.content, c.finish_reason]),
    [
      ['A', 'stop'],
      ['B', 'length'],
    ],
  );
  assert.equal(full.usage.total_tokens, 5);
  assert.equal((await completion(req)).choices[0].finish_reason, 'content_filter');
});
test('native embeddings preserve indices, dimensions, request count, and float32 bytes', async () => {
  for (const model of ['ollama/vector', 'gemini/vector']) {
    const fetch = mockFetch(() =>
      json({
        embeddings: model.startsWith('ollama')
          ? [
              [1, 2],
              [3, 4],
            ]
          : [{ values: [1, 2] }, { values: [3, 4] }],
        prompt_eval_count: 7,
      }),
    );
    const result = await embedding({
      model,
      api_key,
      fetch,
      input: ['one', 'two'],
      dimensions: 2,
      encoding_format: 'base64',
    });
    assert.equal(result.data[1].index, 1);
    assert.equal(Buffer.from(result.data[1].embedding, 'base64').readFloatLE(4), 4);
    if (model.startsWith('gemini')) {
      assert.ok(fetch.calls[0].url.endsWith('vector:batchEmbedContents'));
      assert.equal(fetch.calls[0].body.requests[1].outputDimensionality, 2);
    } else assert.equal(result.usage.total_tokens, 7);
    if (model.startsWith('gemini'))
      await assert.rejects(embedding({ model, api_key, fetch, input: [1, 2] }), BadRequestError);
    await assert.rejects(embedding({ model, api_key, fetch, input: ['one'] }), InvalidResponseError);
  }
});
test('Ollama native chat maps options, images, tool history, NDJSON and final usage', async () => {
  const data = [
    { message: { thinking: 'why', content: '' }, done: false },
    { message: { content: 'hi' }, done: false },
    { message: { tool_calls: [{ function: { name: 'stock', arguments: { sku: 'A' } } }] }, done: false },
    { done: true, prompt_eval_count: 4, eval_count: 2 },
  ];
  const fetch = mockFetch(() => new Response(data.map((d) => JSON.stringify(d)).join('\r\n')));
  const result = await collectStream(
    await completion({ ...common, ...withUsage, model: 'ollama/demo', response_format, fetch }),
  );
  const { body, url } = fetch.calls[0];
  assert.ok(url.endsWith('/api/chat'));
  assert.equal(body.options.num_predict, 72);
  assert.deepEqual(body.options.stop, ['end']);
  assert.deepEqual(body.messages[1].images, ['QUJD']);
  assert.equal(body.messages.at(-1).tool_name, 'stock');
  assert.deepEqual(body.format, response_format.json_schema.schema);
  assert.equal(result.usage.total_tokens, 6);
  assert.equal(result.choices[0].message.tool_calls[0].function.arguments, call.function.arguments);
  assert.equal(result.choices[0].message.reasoning_content, 'why');
});
