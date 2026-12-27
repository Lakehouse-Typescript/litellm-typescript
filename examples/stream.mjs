import { completion } from 'litellm-typescript';

const stream = await completion({
  model: process.env.MODEL ?? 'ollama_chat/qwen2.5:0.5b',
  api_base: process.env.API_BASE,
  api_key: process.env.MODEL_API_KEY,
  messages: [
    { role: 'user', content: process.argv.slice(2).join(' ') || 'What is the capital of France?' },
  ],
  stream: true,
  stream_options: { include_usage: true },
  temperature: 0,
  max_tokens: 64,
});
for await (const chunk of stream) {
  const text = chunk.choices[0]?.delta.content;
  if (text) process.stdout.write(text);
  if (chunk.usage) process.stdout.write('\n' + chunk.usage.total_tokens + ' tokens');
}
process.stdout.write('\n');
