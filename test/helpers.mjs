import { createServer } from 'node:http';
import { once } from 'node:events';

export const messages = [{ role: 'user', content: 'Hello' }];
export const chat = { model: 'main', messages };
export const usage = { prompt_tokens: 7, completion_tokens: 3, total_tokens: 10 };
export const answer = (model = 'out', text = 'Hello') => ({
  id: 'chat-1',
  model,
  created: 1700000000,
  object: 'chat.completion',
  choices: [{ index: 0, message: { role: 'assistant', content: text }, finish_reason: 'stop' }],
  usage,
});
export const chunk = (content, finish_reason = null, index = 0) => ({
  id: 'chat-1',
  model: 'out',
  created: 1700000000,
  object: 'chat.completion.chunk',
  choices: [{ index, delta: typeof content === 'string' ? { content } : content, finish_reason }],
});
export const totals = { ...chunk({}), choices: [], usage };
export const sse = (...data) =>
  data.map((part) => 'data: ' + (typeof part === 'string' ? part : JSON.stringify(part)) + '\n\n').join('');
export function stream(...parts) {
  return new Response(sse(...parts), { headers: { 'content-type': 'text/event-stream' } });
}
export const json = (body, status = 200, headers = {}) => Response.json(body, { status, headers });
export function deployment(model, group = 'main', params = {}, info = {}) {
  return {
    model_name: group,
    litellm_params: { model: 'openai/' + model, api_base: 'http://example.invalid/v1', ...params },
    model_info: { id: model, ...info },
  };
}
export function mockFetch(handle) {
  const calls = [];
  const fetch = async (url, options) => {
    const req = { url, headers: options.headers, body: JSON.parse(options.body), signal: options.signal };
    calls.push(req);
    return handle(req, calls.length);
  };
  fetch.calls = calls;
  return fetch;
}
export async function fixture(t, handle) {
  const calls = [];
  const server = createServer(async (req, res) => {
    const buffers = [];
    for await (const chunk of req) buffers.push(chunk);
    const body = buffers.length ? JSON.parse(Buffer.concat(buffers)) : undefined;
    const request = { url: req.url, method: req.method, headers: req.headers, body };
    calls.push(request);
    const result = await handle(request, res, calls.length);
    if (!res.writableEnded && result !== undefined) {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify(result));
    }
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => {
    server.closeAllConnections();
    server.close();
  });
  return { url: 'http://127.0.0.1:' + server.address().port, calls };
}
