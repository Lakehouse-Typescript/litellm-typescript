import { expectResponse, isObject, InvalidResponseError } from '../errors.js';
import type { EmbeddingRequest, JsonObject, ModelRequest, ModelResult, Operation } from '../types.js';
import { vectorEncoder } from '../vectors.js';
import { records, type Plan } from './common.js';

export const paths: Record<Operation, string> = {
  chat: 'chat/completions',
  embedding: 'embeddings',
  text: 'completions',
  responses: 'responses',
  image: 'images/generations',
  moderation: 'moderations',
  rerank: 'rerank',
};

function validate(op: Operation, data: JsonObject, stream: boolean): ModelResult {
  switch (op) {
    case 'chat':
    case 'text': {
      const choices = records(data.choices);
      expectResponse(choices.length || stream, 'Provider returned empty choices.');
      for (const c of choices) {
        expectResponse(Number.isSafeInteger(c.index));
        if (op === 'text') expectResponse(typeof c.text === 'string');
        else if (stream) {
          if (c.delta == null && c.finish_reason) c.delta = {};
          expectResponse(isObject(c.delta));
        } else expectResponse(isObject(c.message) && c.message.role === 'assistant');
      }
      break;
    }
    case 'responses':
      expectResponse(stream ? typeof data.type === 'string' : Array.isArray(data.output));
      break;
    case 'image':
      records(data.data);
      break;
    case 'moderation':
      records(data.results);
      break;
  }
  return data as ModelResult;
}

export function openAI(op: Operation, model: string, req: ModelRequest, azureVersion?: string): Plan {
  const {
    api_key,
    api_base,
    api_version,
    custom_llm_provider,
    extra_headers,
    timeout,
    signal,
    fetch,
    num_retries,
    extra_body,
    ...payload
  } = req;
  const path = azureVersion
    ? 'openai/deployments/' +
      encodeURIComponent(model) +
      '/' +
      paths[op] +
      '?api-version=' +
      encodeURIComponent(azureVersion)
    : paths[op];
  return {
    path,
    body: { ...payload, model },
    parse(data) {
      if (op === 'rerank' && 'documents' in req) {
        const results = records(data.results);
        const seen = new Set<number>();
        expectResponse(results.length <= (req.top_n ?? req.documents.length), 'Too many rerank results.');
        for (const row of results) {
          const index = row.index;
          expectResponse(
            typeof index === 'number' &&
              Number.isSafeInteger(index) &&
              index >= 0 &&
              index < req.documents.length &&
              !seen.has(index) &&
              Number.isFinite(row.relevance_score),
            'Invalid rerank result.',
          );
          seen.add(index);
          if (req.return_documents === false) delete row.document;
        }
        return data as ModelResult;
      }
      if (op === 'embedding' && 'input' in req) {
        const input = req.input;
        const size = Array.isArray(input) && typeof input[0] !== 'number' ? input.length : 1;
        const items = records(data.data);
        const message = 'Expected one embedding per input.';
        expectResponse(items.length === size, message);
        const seen = new Uint8Array(size);
        const request = req as EmbeddingRequest;
        const encode = vectorEncoder(request.encoding_format === 'base64', request.dimensions);
        for (const item of items) {
          const index = item.index;
          expectResponse(
            typeof index === 'number' &&
              Number.isInteger(index) &&
              index >= 0 &&
              index < size &&
              !seen[index],
            message,
          );
          seen[index] = 1;
          item.embedding = encode(item.embedding);
        }
        data.model ??= model;
      }
      return validate(op, data, false);
    },
    async *stream(events) {
      let finished = false;
      const open = new Set<unknown>();
      for await (const data of events) {
        const part = validate(op, data, true);
        if (op === 'responses') {
          if (data.type === 'error') throw new InvalidResponseError('Provider sent a response error.');
          finished ||= ['response.completed', 'response.failed', 'response.incomplete'].includes(
            String(data.type),
          );
        } else {
          for (const choice of records(data.choices)) {
            if (choice.finish_reason != null) {
              open.delete(choice.index);
              finished = true;
            } else open.add(choice.index);
          }
        }
        yield part;
      }
      expectResponse(finished && !open.size, 'Provider stream ended before the final event.');
    },
  };
}
