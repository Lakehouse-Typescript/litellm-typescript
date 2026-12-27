import { randomUUID } from 'node:crypto';
import { BadRequestError, check, expectResponse, isObject } from '../errors.js';
import type {
  AssistantMessage,
  Completion,
  CompletionChunk,
  CompletionRequest,
  Delta,
  EmbeddingRequest,
  EmbeddingResponse,
  JsonObject,
  Message,
  ModelResult,
  ToolCall,
  Usage,
} from '../types.js';

export interface Plan {
  path: string;
  headers?: Record<string, string>;
  body: JsonObject;
  ndjson?: boolean;
  parse(data: JsonObject): ModelResult;
  stream?(events: AsyncIterable<JsonObject>): AsyncGenerator<ModelResult>;
}

export function isCount(n: unknown): n is number {
  return typeof n === 'number' && Number.isSafeInteger(n) && n >= 0;
}
export function count(n: unknown) {
  return isCount(n) ? n : 0;
}
export function usage(input: unknown, output: unknown): Usage {
  const prompt_tokens = count(input),
    completion_tokens = count(output);
  return { prompt_tokens, completion_tokens, total_tokens: prompt_tokens + completion_tokens };
}
export function records(value: unknown): JsonObject[] {
  expectResponse(Array.isArray(value) && value.every(isObject));
  return value;
}
export function toolCall(id: unknown, name: unknown, args: unknown): ToolCall {
  expectResponse(typeof name === 'string' && name.length);
  return {
    id: typeof id === 'string' && id ? id : 'call_' + randomUUID(),
    type: 'function',
    function: { name, arguments: typeof args === 'string' ? args : JSON.stringify(args ?? {}) },
  };
}
export function argumentsOf(call: ToolCall): JsonObject {
  let args: unknown;
  try {
    args = JSON.parse(call.function.arguments);
  } catch {
    throw new BadRequestError('Expected JSON tool arguments.');
  }
  check(isObject(args), 'Expected tool arguments to be an object.');
  return args;
}
export function partsOf(message: Message) {
  const c = message.content;
  return typeof c === 'string' ? [{ type: 'text' as const, text: c }] : (c ?? []);
}
export function dataImage(url: string) {
  const match = /^data:(image\/[a-z0-9.+-]+);base64,([\w+/=]+)$/i.exec(url);
  if (match) return { mimeType: match[1]!, data: match[2]! };
}
export function stops(req: CompletionRequest) {
  return typeof req.stop === 'string' ? [req.stop] : (req.stop ?? undefined);
}
export function textInputs(req: EmbeddingRequest): readonly string[] {
  const inputs = typeof req.input === 'string' ? [req.input] : req.input;
  check(
    inputs.every((v) => typeof v === 'string'),
    'This provider expects text embedding input.',
  );
  return inputs as readonly string[];
}
export function encodeVector(vector: unknown, base64: boolean): string | number[] {
  if (typeof vector === 'string') {
    const bytes = Buffer.from(vector, 'base64');
    expectResponse(
      bytes.length > 0 && bytes.length % 4 === 0 && bytes.toString('base64') === vector,
      'Invalid base64 embedding.',
    );
    if (base64) return vector;
    vector = Array.from({ length: bytes.length / 4 }, (_, i) => bytes.readFloatLE(i * 4));
  }
  expectResponse(
    Array.isArray(vector) && vector.length && vector.every(Number.isFinite),
    'Invalid embedding vector.',
  );
  if (!base64) return vector as number[];
  const bytes = Buffer.allocUnsafe(vector.length * 4);
  vector.forEach((x, i) => bytes.writeFloatLE(x, i * 4));
  return bytes.toString('base64');
}

export function embeddings(
  model: string,
  req: EmbeddingRequest,
  vectors: unknown,
  inputTokens: unknown,
): EmbeddingResponse {
  expectResponse(
    Array.isArray(vectors) && vectors.length === textInputs(req).length,
    'Expected one embedding per input.',
  );
  const data = vectors.map((v: unknown, index: number) => {
    const embedding = encodeVector(v, req.encoding_format === 'base64');
    return { object: 'embedding' as const, index, embedding };
  });
  const prompt_tokens = count(inputTokens);
  return {
    object: 'list',
    model,
    data,
    ...(isCount(inputTokens) && { usage: { prompt_tokens, total_tokens: prompt_tokens } }),
  };
}

export class Chat {
  private readonly meta;
  private readonly started = new Set<number>();
  constructor(model: string, id?: unknown) {
    this.meta = {
      model,
      created: Math.floor(Date.now() / 1000),
      id: typeof id === 'string' && id ? id : 'chatcmpl-' + randomUUID(),
    };
  }
  full(message: AssistantMessage, finish_reason: string, usage?: Usage): Completion {
    return {
      ...this.meta,
      object: 'chat.completion',
      choices: [{ index: 0, message, finish_reason }],
      ...(usage && { usage }),
    };
  }
  chunk(delta: Delta, finish_reason: string | null = null, index = 0): CompletionChunk {
    if (!this.started.has(index)) {
      delta = { role: 'assistant', ...delta };
      this.started.add(index);
    }
    return { ...this.meta, object: 'chat.completion.chunk', choices: [{ index, delta, finish_reason }] };
  }
  totals(usage: Usage): CompletionChunk {
    return { ...this.meta, object: 'chat.completion.chunk', choices: [], usage };
  }
}

export function assistant(content: string, calls: ToolCall[], reasoning?: string): AssistantMessage {
  return {
    role: 'assistant',
    content: !content && calls.length ? null : content,
    ...(calls.length && { tool_calls: calls }),
    ...(reasoning && { reasoning_content: reasoning }),
  };
}
