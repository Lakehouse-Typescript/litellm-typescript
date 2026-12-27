import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Router, startProxy, parseConfig, BadRequestError } from 'litellm-typescript';
import { answer, chat, deployment, json } from './helpers.mjs';

async function storage(t) {
  const dir = await mkdtemp(join(tmpdir(), 'litellm-keys-'));
  t.after(() => rm(dir, { force: true, recursive: true }));
  const database_path = join(dir, 'gateway.sqlite');
  const master_key = 'master-only-value';
  const config = {
    master_key,
    port: 0,
    database_path,
    virtual_keys: [{ key: 'configured-key', models: ['main'] }],
  };
  async function open(extra = {}) {
    const router = new Router({
      model_list: [
        deployment(
          'local',
          'main',
          { api_key: 'upstream-test-key' },
          { input_cost_per_token: 0.01, output_cost_per_token: 0.02 },
        ),
      ],
      fetch: async () => json(answer()),
    });
    const proxy = await startProxy({ ...config, router, ...extra });
    t.after(() => proxy.close());
    const request = async (path, key = master_key, body) => {
      const response = await fetch(proxy.url + path, {
        method: body === undefined ? 'GET' : 'POST',
        headers: { authorization: 'Bearer ' + key },
        body: JSON.stringify(body),
      });
      return { status: response.status, ...(await response.json()) };
    };
    return { ...proxy, request };
  }
  return { open, database_path };
}

test('SQLite restores generated credentials, spend, expiration and revocation across restarts', async (t) => {
  const { open, database_path } = await storage(t);
  const first = await open();
  const created = await first.request('/key/generate', undefined, {
    models: ['main'],
    max_budget: 0.1,
    duration: '2h',
  });
  const { key } = created;
  assert.equal(created.status, 200);
  const payload = { ...chat, messages: [{ role: 'user', content: 'test-private-prompt' }] };
  assert.equal((await first.request('/chat/completions', key, payload)).status, 200);
  assert.equal((await first.request('/chat/completions', 'configured-key', payload)).status, 200);
  await first.close();
  const second = await open();
  const { info } = await second.request('/key/info', key);
  assert.equal(info.id, created.id);
  assert.equal(info.expires, created.expires);
  assert.equal(info.spend, 0.13);
  assert.equal(info.total_tokens, 10);
  assert.equal(info.requests, 1);
  assert.equal((await second.request('/chat/completions', key, chat)).status, 403);
  assert.equal((await second.request('/key/info', 'configured-key')).info.spend, 0.13);
  assert.equal(
    (await second.request('/key/delete', undefined, { keys: [key, 'configured-key'] })).deleted_keys,
    2,
  );
  await second.close();
  const third = await open();
  for (const revoked of [key, 'configured-key'])
    assert.equal((await third.request('/models', revoked)).status, 401);
  await third.close();
  const bytes = await readFile(database_path);
  for (const secret of [
    key,
    'test-private-prompt',
    'upstream-test-key',
    'master-only-value',
    'configured-key',
  ])
    assert.equal(bytes.includes(secret), false);
});
test('SQLite allows one owner, releases after shutdown, and keeps removed configured keys inactive', async (t) => {
  const { open } = await storage(t);
  const first = await open();
  await assert.rejects(open(), /locked|busy/i);
  await first.close();
  const next = await open({ virtual_keys: [] });
  assert.equal((await next.request('/models', 'configured-key')).status, 401);
});
test('configuration checks key policies, persistent access and request ceilings before binding', () => {
  const model_list = [deployment('a')];
  for (const config of [
    { general_settings: { database_path: 'demo.sqlite' } },
    { general_settings: { master_key: '' } },
    { general_settings: { max_body_bytes: -1 } },
    { virtual_keys: [{ key: 'key', models: ['unknown'] }] },
    { virtual_keys: [{ key: 'key', max_budget: 1 }] },
    { virtual_keys: [{ key: 'key', duration: '0m' }] },
  ]) {
    assert.throws(() => parseConfig(JSON.stringify({ model_list, ...config }), {}), BadRequestError);
  }
});
