import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { OpenAI } from 'openai';
import { Router, startProxy, collectStream, completion, embedding } from 'litellm-typescript';

const ollamaRoot = resolve(process.env.OLLAMA_TS_ROOT ?? '../ollama-typescript');
const vllmRoot = resolve(process.env.VLLM_TS_ROOT ?? '../vllm-typescript');
const ollama = await import(pathToFileURL(resolve(ollamaRoot, 'dist/index.js')).href);
const vllm = await import(pathToFileURL(resolve(vllmRoot, 'dist/index.js')).href);
const store = new ollama.ModelStore(process.env.OLLAMA_TS_MODELS ?? resolve(ollamaRoot, '.local/models'));
const qwen = 'qwen2.5:0.5b',
  mini = 'all-minilm',
  smol = 'smollm2:135m';
const question = [{ role: 'user', content: 'What is the capital of France?' }];
const docs = ['Database schema migration', 'A puppy runs', 'A train goes by'];
const query = 'A dog is running';
const schema = {
  type: 'object',
  properties: { capital: { enum: ['Paris', 'London', 'Berlin'] } },
  required: ['capital'],
};

async function gateway(provider, model, url, run) {
  const router = new Router({
    model_list: [
      {
        model_name: 'local',
        litellm_params: { model: provider + '/' + model, api_base: url, timeout: 120 },
      },
    ],
  });
  const proxy = await startProxy({ router, master_key: 'local-example', port: 0 });
  const client = new OpenAI({ baseURL: proxy.url + '/v1', apiKey: 'local-example', maxRetries: 0 });
  try {
    await run(client, router);
    const stats = router.stats()[0];
    assert.equal(stats.active, 0);
    assert.equal(stats.failures, 0);
    assert.ok(stats.total_tokens > 0);
    console.log(provider, model, stats.successes, 'requests,', stats.total_tokens, 'tokens');
  } finally {
    await proxy.close();
  }
}
async function checkText(client) {
  const req = { model: 'local', messages: question, temperature: 0, max_tokens: 32 };
  const reply = await client.chat.completions.create(req);
  const streamed = await collectStream(
    await client.chat.completions.create({ ...req, stream: true, stream_options: { include_usage: true } }),
  );
  assert.match(reply.choices[0].message.content, /Paris/);
  assert.equal(streamed.choices[0].message.content, reply.choices[0].message.content);
  assert.equal(streamed.usage.total_tokens, reply.usage.total_tokens);
  console.log('Complete and streamed replies agree:', reply.choices[0].message.content);
}
async function checkVectors(client) {
  const { data } = await client.embeddings.create({ model: 'local', input: [query, ...docs] });
  assert.equal(data.length, 4);
  assert.ok(data.every((d) => d.embedding.length === 384));
  const scores = data
    .slice(1)
    .map((d) => d.embedding.reduce((sum, x, i) => sum + x * data[0].embedding[i], 0));
  const best = scores.indexOf(Math.max(...scores));
  assert.equal(best, 1);
  console.log('384-dimensional nearest match:', docs[best]);
}
async function structured(client) {
  const result = await client.chat.completions.create({
    model: 'local',
    temperature: 0,
    max_tokens: 64,
    messages: [{ role: 'user', content: 'Return JSON with the capital of France.' }],
    response_format: { type: 'json_schema', json_schema: { name: 'city', schema } },
  });
  const output = JSON.parse(result.choices[0].message.content);
  assert.deepEqual(output, { capital: 'Paris' });
  console.log('Structured output:', output);
}
const server = await ollama.startServer({ port: 0, threads: 2, store });
try {
  await gateway('ollama_chat', qwen, server.url, checkText);
  await gateway('ollama', mini, server.url, checkVectors);
  await gateway('ollama', smol, server.url, structured);
  const req = {
    api_base: server.url,
    model: 'ollama_chat/' + smol,
    temperature: 0,
    max_tokens: 64,
    messages: [{ role: 'user', content: 'Get the weather for Paris.' }],
    tool_choice: 'required',
    tools: [
      {
        type: 'function',
        function: {
          name: 'weather',
          description: 'Local weather by city',
          parameters: {
            type: 'object',
            properties: { city: { enum: ['Paris', 'Rome'] } },
            required: ['city'],
          },
        },
      },
    ],
  };
  const call = (await collectStream(await completion({ ...req, stream: true }))).choices[0].message
    .tool_calls[0];
  assert.equal(call.function.name, 'weather');
  assert.ok(['Paris', 'Rome'].includes(JSON.parse(call.function.arguments).city));
  console.log('Streamed tool call:', call.function.name, call.function.arguments);
  const vectors = await embedding({ model: 'ollama/' + mini, api_base: server.url, input: docs });
  assert.equal(vectors.data.length, 3);
} finally {
  await server.close();
}

async function local(model, run) {
  const file = store.blob((await store.get(model)).blob);
  const llm = await vllm.LLM.load({
    model: file,
    servedModelName: model,
    blockSize: 4,
    maxNumBatchedTokens: 8,
  });
  try {
    const endpoint = await vllm.startServer(llm, { port: 0 });
    try {
      await gateway('hosted_vllm', model, endpoint.url + '/v1', run);
    } finally {
      await endpoint.close();
    }
  } finally {
    await llm.close();
  }
}
await local(mini, async (client, router) => {
  await checkVectors(client);
  const ranks = await router.rerank({ model: 'local', query, documents: docs, top_n: 2 });
  assert.equal(ranks.results.length, 2);
  assert.equal(ranks.results[0].index, 1);
  console.log('Reranked top match:', docs[ranks.results[0].index]);
});
await local(qwen, checkText);
await local(smol, structured);
