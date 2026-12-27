import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import { once } from 'node:events';
import { createInterface } from 'node:readline';
import { promisify } from 'node:util';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { answer, chunk, fixture, sse, chat } from './helpers.mjs';

const exec = promisify(execFile);
const cli = (...args) => exec(process.execPath, ['dist/cli.js', ...args], { timeout: 8000 });
async function config(t, data) {
  const dir = await mkdtemp(join(tmpdir(), 'litellm-config-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, 'gateway.yaml');
  await writeFile(path, data);
  return path;
}
test('CLI prints help and package version and reports invalid commands', async () => {
  assert.match((await cli('--help')).stdout, /serve --config/);
  assert.match((await cli('--version')).stdout, /^\d+\.\d+\.\d+/);
  await assert.rejects(cli('unrecognized'), (err) => err.code === 1 && !err.stderr.includes('at main'));
});
test('CLI chat, embed, and piped prompts reach the configured server', async (t) => {
  const { url, calls } = await fixture(t, ({ body }, res) => {
    if (body.input) return { object: 'list', data: [{ object: 'embedding', index: 0, embedding: [1, 2] }] };
    if (body.stream) {
      res.end(sse(chunk('Hello'), chunk({}, 'stop'), '[DONE]'));
      return;
    }
    return answer(body.model);
  });
  const args = ['--model', 'openai/demo', '--api-base', url + '/v1'];
  assert.equal((await cli('chat', ...args, 'Hey')).stdout, 'Hello\n');
  assert.equal(
    JSON.parse((await cli('chat', ...args, 'Hi', '--json', '--max-tokens', '10')).stdout).model,
    'demo',
  );
  assert.equal(calls[1].body.max_tokens, 10);
  assert.deepEqual(JSON.parse((await cli('embed', ...args, 'apple')).stdout).data[0].embedding, [1, 2]);
  const child = spawn(process.execPath, ['dist/cli.js', 'chat', ...args]);
  const done = once(child, 'exit');
  child.stdin.end('from stdin');
  assert.equal((await done)[0], 0);
  assert.equal(calls.at(-1).body.messages[0].content, 'from stdin');
});
test('CLI reads YAML, serves on a free port, forwards an authenticated request and shuts down', async (t) => {
  const { url } = await fixture(t, ({ body }) => answer(body.model));
  const file = await config(
    t,
    `model_list:
  - model_name: main
    litellm_params:
      model: openai/demo
      api_base: ${url}/v1
general_settings:
  master_key: demo-key
`,
  );
  assert.match((await cli('check', '-c', file)).stdout, /main/);
  const child = spawn(process.execPath, ['dist/cli.js', 'serve', '--config', file, '--port', '0'], {
    timeout: 10000,
  });
  t.after(() => child.kill());
  const lines = createInterface({ input: child.stdout });
  const [line] = await once(lines, 'line', { signal: AbortSignal.timeout(4000) });
  assert.match(line, /^Listening on http:/);
  const gateway = line.split(' ').at(-1);
  const result = await fetch(gateway + '/v1/chat/completions', {
    method: 'POST',
    headers: { authorization: 'Bearer demo-key', 'content-type': 'application/json' },
    body: JSON.stringify(chat),
  });
  assert.equal((await result.json()).model, 'demo');
  const done = once(child, 'exit');
  child.kill('SIGTERM');
  assert.equal((await done)[0], 0);
});
