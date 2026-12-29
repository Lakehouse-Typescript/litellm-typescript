import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  BadRequestError,
  InvalidResponseError,
  embedding,
  embeddingMatrix,
  rerank,
} from 'litellm-typescript';
import { mockFetch, json } from './helpers.mjs';

const api_base = 'http://example.invalid';
const model = 'ollama/tiny';
const options = { api_base, model, num_retries: 0 };
const packed = (...values) => {
  const b = Buffer.alloc(values.length * 4);
  values.forEach((x, i) => b.writeFloatLE(x, i * 4));
  return b.toString('base64');
};
const row = (index, embedding) => ({ object: 'embedding', index, embedding });

test('Ollama uses its compatible endpoint for token lists and preserves native text requests', async () => {
  const fetch = mockFetch(({ body, url }) => {
    if (url.endsWith('/api/embed')) return json({ embeddings: [[1, 2]] });
    const n = Array.isArray(body.input[0]) ? body.input.length : 1;
    return json({ object: 'list', data: Array.from({ length: n }, (_, i) => row(i, packed(i, 0))) });
  });
  for (const base of [api_base, api_base + '/api/', api_base + '/v1']) {
    for (const input of [
      [0, 1],
      [[0], [1], [0]],
    ]) {
      const response = await embedding({
        ...options,
        api_base: base,
        fetch,
        input,
        encoding_format: 'base64',
        dimensions: 2,
      });
      const request = fetch.calls.at(-1);
      assert.equal(request.url, api_base + '/v1/embeddings');
      assert.deepEqual(request.body, { model: 'tiny', input, encoding_format: 'base64', dimensions: 2 });
      assert.equal(response.data.length, Array.isArray(input[0]) ? 3 : 1);
    }
  }
  await embedding({ ...options, input: 'R', fetch });
  assert.equal(fetch.calls.at(-1).url, api_base + '/api/embed');
  await embedding({ ...options, api_base: api_base + '/v1', input: 'R', fetch });
  assert.equal(fetch.calls.at(-1).url, api_base + '/v1/embeddings');
  const n = fetch.calls.length;
  for (const input of [[0, , 1], [['R']], [[0], , [1]], ['a', , 'b']])
    await assert.rejects(embedding({ ...options, input, fetch }), BadRequestError);
  assert.equal(fetch.calls.length, n);
});

test('indexed vectors become a row-major float32 matrix in an exact output subview', () => {
  const data = [row(2, packed(-0, 1.5)), row(0, [0.1, -2]), row(1, packed(1, -1))];
  const before = structuredClone(data);
  const storage = new Float32Array(8).fill(99);
  const out = storage.subarray(1, -1);
  const result = embeddingMatrix({ data }, { out });
  assert.equal(result.data, out);
  assert.equal(result.rows, 3);
  assert.equal(result.dimensions, 2);
  assert.deepEqual(storage, Float32Array.of(99, 0.1, -2, 1, -1, -0, 1.5, 99));
  assert.deepEqual(embeddingMatrix({ data }).data, out);
  assert.deepEqual(data, before);
  for (const target of [new Float32Array(5), new Float32Array(7), new Float64Array(6)])
    assert.throws(() => embeddingMatrix({ data }, { out: target }), BadRequestError);
});

test('a failed matrix transfer leaves the output and all sentinels untouched', () => {
  const target = new Float32Array(4).fill(41);
  for (const data of [
    [],
    [null],
    [row(-1, [1])],
    [row(1, [1])],
    [row(0, [1]), row(0, [2])],
    ...[[1], [1, 2, 3], [1, 1e100], [, 1], [null, 1], packed(NaN, 0), packed(1, Infinity), 'AAAAAB=='].map(
      (v) => [row(0, [0, 0]), row(1, v)],
    ),
  ]) {
    assert.throws(() => embeddingMatrix({ data }, { out: target }), InvalidResponseError);
    assert.deepEqual(target, new Float32Array(4).fill(41));
  }
});

test('validates packed, numeric, requested and inferred dimensions across providers', async () => {
  for (const model of ['openai/tiny', 'ollama/tiny', 'gemini/tiny']) {
    for (const [bad, dimensions] of [
      [packed(NaN, 1), 2],
      [packed(1, Infinity), 2],
      [[1, 1e100], 2],
      [[1, 2], 3],
      [packed(1), undefined],
    ]) {
      const vectors = [[1, 2], bad];
      const fetch = async () =>
        json({
          data: vectors.map((v, i) => row(i, v)),
          embeddings: model.startsWith('gemini') ? vectors.map((values) => ({ values })) : vectors,
        });
      await assert.rejects(
        embedding({ ...options, model, fetch, input: ['a', 'b'], encoding_format: 'base64', dimensions }),
        InvalidResponseError,
      );
    }
  }
});

test('rerank retains source indices and respects the requested document projection', async () => {
  const ranked = { index: 1, relevance_score: 1, document: { text: 'B' } };
  const run = (results, opts = {}) =>
    rerank({
      ...options,
      model: 'vllm/tiny',
      query: 'B',
      documents: ['A', 'B', 'B'],
      fetch: async () => json({ results }),
      ...opts,
    });
  assert.deepEqual((await run([ranked])).results, [ranked]);
  const slim = await run([ranked, { ...ranked, index: 2 }], { return_documents: false, top_n: 2 });
  assert.deepEqual(slim.results, [
    { index: 1, relevance_score: 1 },
    { index: 2, relevance_score: 1 },
  ]);
  for (const results of [
    [ranked, ranked],
    [{ ...ranked, index: 3 }],
    [{ ...ranked, index: -1 }],
    [{ ...ranked, relevance_score: null }],
  ]) {
    await assert.rejects(run(results), InvalidResponseError);
  }
  await assert.rejects(run([ranked, { ...ranked, index: 2 }], { top_n: 1 }), InvalidResponseError);
  await assert.rejects(run([], { return_documents: 'false' }), BadRequestError);
});
