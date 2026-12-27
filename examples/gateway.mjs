import { LiteLLM, Router, startProxy } from 'litellm-typescript';

// Serve a small, deterministic embedding fixture over the gateway's real HTTP API.
const router = new Router({
  model_list: [{ model_name: 'search', litellm_params: { model: 'ollama/local' } }],
  fetch: async (_url, { body }) => {
    const { input } = JSON.parse(body);
    return Response.json({
      embeddings: input.map((text) => [text.length, text.split(' ').length]),
      prompt_eval_count: 5,
    });
  },
});
const proxy = await startProxy({ router, port: 0, master_key: 'local-demo' });
try {
  const client = new LiteLLM({ api_base: proxy.url + '/v1', api_key: 'local-demo' });
  const result = await client.embedding({ model: 'openai/search', input: ['red apple', 'green pear'] });
  for (const { index, embedding } of result.data) console.log(index, embedding.join(', '));
} finally {
  await proxy.close();
}
