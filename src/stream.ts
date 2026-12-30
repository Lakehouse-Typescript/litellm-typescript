import { expectResponse, InvalidResponseError, isObject, providerError } from './errors.js';
import type {
  Completion,
  CompletionChunk,
  Delta,
  Message,
  JsonObject,
  TextCompletion,
  TextLogprobs,
  ToolCall,
} from './types.js';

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

// Compatible SDKs model additional roles and tool kinds. Check the actual
// values as they arrive while keeping the SDK's own output type precise.
type InputCall = Omit<NonNullable<Delta['tool_calls']>[number], 'type'> & { type?: string };
type InputDelta = Omit<Delta, 'role' | 'tool_calls'> & { role?: Message['role']; tool_calls?: InputCall[] };
type InputChoice = Omit<CompletionChunk['choices'][number], 'delta'> & { delta: InputDelta };
type InputChunk = Omit<CompletionChunk, 'choices'> & { choices: InputChoice[] };
type Choice = Completion['choices'][number];
type TextChoice = TextCompletion['choices'][number];

function append<T>(target: T[], values: T[]) {
  expectResponse(Array.isArray(values), 'Invalid streamed token data.');
  for (const value of values) {
    target.push(value);
  }
}

function metadata(choice: Choice | TextChoice, part: InputChoice | TextChoice) {
  choice.finish_reason = part.finish_reason ?? choice.finish_reason;
  if (part.stop_reason !== undefined) {
    choice.stop_reason = part.stop_reason;
  }
  if (part.token_ids != null) {
    append((choice.token_ids ??= []), part.token_ids);
  }
  if (part.prompt_token_ids != null) {
    choice.prompt_token_ids ??= [...part.prompt_token_ids];
  }
}

function chatScores(choice: Choice, part: Choice['logprobs']) {
  if (part === undefined) {
    return;
  }
  if (part === null) {
    choice.logprobs ??= null;
    return;
  }
  const scores = (choice.logprobs ??= {});
  for (const key of ['content', 'refusal'] as const) {
    const rows = part[key];
    if (rows === null) {
      scores[key] ??= null;
    } else if (rows !== undefined) {
      append((scores[key] ??= []), rows);
    }
  }
}

class Accumulator {
  private first?: InputChunk;
  private readonly choices = new Map<number, Choice>();
  private readonly tools = new Map<number, Map<number, ToolCall>>();
  private usage?: Completion['usage'];
  private promptIds?: number[];
  add(chunk: InputChunk) {
    this.first ??= chunk;
    this.usage = chunk.usage ?? this.usage;
    if (chunk.prompt_token_ids != null) {
      this.promptIds ??= [...chunk.prompt_token_ids];
    }
    for (const part of chunk.choices) {
      const { index, delta } = part;
      expectResponse(delta.role == null || delta.role === 'assistant', 'Expected an assistant stream.');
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
        expectResponse(part.type == null || part.type === 'function', 'Expected a function call.');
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
      metadata(choice, part);
      chatScores(choice, part.logprobs);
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
      ...(this.promptIds && { prompt_token_ids: this.promptIds }),
    };
  }
}
export function streamChunkBuilder(chunks: Iterable<InputChunk>): Completion {
  const result = new Accumulator();
  for (const chunk of chunks) result.add(chunk);
  return result.finish();
}
export async function collectStream(
  chunks: AsyncIterable<InputChunk> | Iterable<InputChunk>,
): Promise<Completion> {
  const result = new Accumulator();
  for await (const chunk of chunks) result.add(chunk);
  return result.finish();
}

function textScores(choice: TextChoice, part: TextLogprobs | null | undefined) {
  if (part === undefined) {
    return;
  }
  if (part === null) {
    choice.logprobs ??= null;
    return;
  }
  const scores = (choice.logprobs ??= {});
  if (part.tokens !== undefined) {
    append((scores.tokens ??= []), part.tokens);
  }
  if (part.token_logprobs !== undefined) {
    append((scores.token_logprobs ??= []), part.token_logprobs);
  }
  if (part.top_logprobs !== undefined) {
    append((scores.top_logprobs ??= []), part.top_logprobs);
  }
  if (part.text_offset !== undefined) {
    append((scores.text_offset ??= []), part.text_offset);
  }
}

/** Merge interleaved text choices, retaining the server's absolute token offsets. */
export async function collectTextStream(
  chunks: AsyncIterable<TextCompletion> | Iterable<TextCompletion>,
): Promise<TextCompletion> {
  const choices = new Map<number, TextChoice>();
  let first: TextCompletion | undefined;
  let usage: TextCompletion['usage'];
  for await (const chunk of chunks) {
    first ??= chunk;
    usage = chunk.usage ?? usage;
    for (const part of chunk.choices) {
      const { index, text, logprobs } = part;
      const choice: TextChoice = choices.get(index) ?? { index, text: '', finish_reason: null };
      choices.set(index, choice);
      choice.text += text;
      metadata(choice, part);
      textScores(choice, logprobs);
    }
  }
  expectResponse(first && choices.size, 'Expected at least one streamed choice.');
  return {
    id: first.id,
    model: first.model,
    created: first.created,
    object: 'text_completion',
    choices: [...choices.values()].sort((a, b) => a.index - b.index),
    ...(usage && { usage }),
  };
}
