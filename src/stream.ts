import { expectResponse, InvalidResponseError, isObject, providerError } from './errors.js';
import type { Completion, CompletionChunk, JsonObject, ToolCall } from './types.js';

// Split after decoding so line endings and UTF-8 code points can cross reads.
async function* lines(body: ReadableStream<Uint8Array>, signal?: AbortSignal) {
  const reader = body.getReader();
  const cancel = () => {
    void reader.cancel(signal?.reason).catch(() => {});
  };
  signal?.addEventListener('abort', cancel, { once: true });
  const decoder = new TextDecoder('utf-8', { fatal: true });
  const endings = /\r\n?|\n/g;
  const limit = 16 * 1024 * 1024;
  let line = '',
    skipLF = false;
  try {
    for (;;) {
      signal?.throwIfAborted();
      const { value, done } = await reader.read();
      signal?.throwIfAborted();
      const text = decoder.decode(value, { stream: !done });
      let start = skipLF && text.startsWith('\n') ? 1 : 0;
      if (text.length) skipLF = text.endsWith('\r');
      endings.lastIndex = start;
      for (let match; (match = endings.exec(text));) {
        expectResponse(line.length + match.index - start <= limit, 'Provider stream line is too large.');
        signal?.throwIfAborted();
        yield line + text.slice(start, match.index);
        line = '';
        start = endings.lastIndex;
      }
      line += text.slice(start);
      expectResponse(line.length <= limit, 'Provider stream line is too large.');
      if (done) break;
    }
    if (line.length) yield line;
  } finally {
    signal?.removeEventListener('abort', cancel);
    cancel();
    reader.releaseLock();
  }
}

export function parseRecord(text: string): JsonObject {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    throw new InvalidResponseError('Provider sent invalid JSON.');
  }
  expectResponse(isObject(data));
  if (data.error) throw providerError(502, data);
  return data;
}

export async function* events(
  response: Response,
  ndjson = false,
  signal?: AbortSignal,
): AsyncGenerator<JsonObject> {
  expectResponse(response.body, 'Provider sent an empty stream.');
  let data = '';
  for await (const line of lines(response.body, signal)) {
    if (ndjson) {
      if (line.trim()) yield parseRecord(line);
    } else if (line === '') {
      if (!data) continue;
      if (data.trim() === '[DONE]') return;
      yield parseRecord(data);
      data = '';
    } else if (line === 'data' || line.startsWith('data:')) {
      data += (data ? '\n' : '') + line.slice(line[5] === ' ' ? 6 : 5);
      expectResponse(data.length <= 16 * 1024 * 1024, 'Provider event is too large.');
    }
  }
  if (data && data.trim() !== '[DONE]') yield parseRecord(data);
}

type Choice = Completion['choices'][number];
class Accumulator {
  private first?: CompletionChunk;
  private readonly choices = new Map<number, Choice>();
  private readonly tools = new Map<number, Map<number, ToolCall>>();
  private usage?: Completion['usage'];
  add(chunk: CompletionChunk) {
    this.first ??= chunk;
    this.usage = chunk.usage ?? this.usage;
    for (const { index, delta, finish_reason } of chunk.choices) {
      const choice: Choice = this.choices.get(index) ?? {
        index,
        message: { role: 'assistant', content: null },
        finish_reason: null,
      };
      this.choices.set(index, choice);
      const message = choice.message;
      for (const key of ['content', 'reasoning_content', 'refusal'] as const) {
        if (delta[key] != null) message[key] = (message[key] ?? '') + delta[key];
      }
      for (const part of delta.tool_calls ?? []) {
        const calls = this.tools.get(index) ?? new Map<number, ToolCall>();
        this.tools.set(index, calls);
        const call = calls.get(part.index) ?? {
          id: '',
          type: 'function',
          function: { name: '', arguments: '' },
        };
        if (part.id) call.id = part.id;
        if (part.thought_signature) call.thought_signature = part.thought_signature;
        call.function.name += part.function?.name ?? '';
        call.function.arguments += part.function?.arguments ?? '';
        calls.set(part.index, call);
      }
      choice.finish_reason = finish_reason ?? choice.finish_reason;
    }
  }
  finish(): Completion {
    expectResponse(this.first && this.choices.size, 'Expected at least one streamed choice.');
    const { id, model, created } = this.first;
    const choices = [...this.choices.values()].sort((a, b) => a.index - b.index);
    for (const choice of choices) {
      const calls = this.tools.get(choice.index);
      if (calls) choice.message.tool_calls = [...calls].sort(([a], [b]) => a - b).map(([, v]) => v);
    }
    return {
      id,
      model,
      created,
      object: 'chat.completion',
      choices,
      ...(this.usage && { usage: this.usage }),
    };
  }
}
export function streamChunkBuilder(chunks: Iterable<CompletionChunk>): Completion {
  const result = new Accumulator();
  for (const chunk of chunks) result.add(chunk);
  return result.finish();
}
export async function collectStream(
  chunks: AsyncIterable<CompletionChunk> | Iterable<CompletionChunk>,
): Promise<Completion> {
  const result = new Accumulator();
  for await (const chunk of chunks) result.add(chunk);
  return result.finish();
}
