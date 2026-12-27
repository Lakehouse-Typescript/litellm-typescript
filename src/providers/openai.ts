import { expectResponse, isObject, InvalidResponseError } from '../errors.js';
import type { JsonObject, ModelRequest, ModelResult, Operation } from '../types.js';
import { encodeVector, records, type Plan } from './common.js';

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
    case 'rerank':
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
      if (op === 'embedding' && 'input' in req) {
        const input = req.input;
        const size = Array.isArray(input) && typeof input[0] !== 'number' ? input.length : 1;
        const items = records(data.data);
        expectResponse(
          items.length === size &&
            new Set(items.map((d) => d.index)).size === size &&
            items.every(
              (d) =>
                typeof d.index === 'number' &&
                Number.isSafeInteger(d.index) &&
                d.index >= 0 &&
                d.index < size,
            ),
          'Expected one embedding per input.',
        );
        const base64 = 'encoding_format' in req && req.encoding_format === 'base64';
        for (const item of items) item.embedding = encodeVector(item.embedding, base64);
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
