// Run `npm run demo` from the repository root.

import { Router } from 'litellm-typescript';

// The local fixture gives the primary deployment one busy response.
async function provider(_url, { body }) {
  const { model } = JSON.parse(body);
  if (model === 'primary') return Response.json({ error: { message: 'Busy' } }, { status: 503 });
  return Response.json({
    id: 'chat-demo',
    object: 'chat.completion',
    created: Math.floor(Date.now() / 1000),
    model,
    choices: [{ index: 0, message: { role: 'assistant', content: 'Paris' }, finish_reason: 'stop' }],
    usage: { prompt_tokens: 7, completion_tokens: 1, total_tokens: 8 },
  });
}
const router = new Router({
  model_list: ['primary', 'backup'].map((name) => ({
    model_name: 'travel',
    litellm_params: { model: 'openai/' + name, api_base: 'http://local.invalid/v1' },
    model_info: { id: name },
  })),
  num_retries: 1,
  cache_responses: true,
  fetch: provider,
  onEvent({ deployment, outcome }) {
    console.log(deployment ?? 'travel', outcome);
  },
});
const question = {
  model: 'travel',
  messages: [{ role: 'user', content: 'What is the capital of France?' }],
};
const result = await router.completion(question);
console.log(result.choices[0].message.content);
await router.completion(question);
