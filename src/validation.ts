import { check, isObject } from './errors.js';
import type { JsonObject, ModelRequest, Operation } from './types.js';

export function nonempty(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0;
}
function tokens(value: unknown) {
  if (!Array.isArray(value) || !value.length) return false;
  for (const id of value) if (!Number.isSafeInteger(id) || id < 0) return false;
  return true;
}
function validInput(value: unknown) {
  if (typeof value === 'string') return true;
  if (!Array.isArray(value) || !value.length) return false;
  if (typeof value[0] === 'number') return tokens(value);
  const text = typeof value[0] === 'string';
  for (const item of value) if (text ? typeof item !== 'string' : !tokens(item)) return false;
  return true;
}
function validPart(p: unknown) {
  return (
    isObject(p) &&
    ((p.type === 'text' && typeof p.text === 'string') ||
      (p.type === 'image_url' && isObject(p.image_url) && nonempty(p.image_url.url)))
  );
}
function messages(value: unknown) {
  check(Array.isArray(value) && value.length, 'messages must contain at least one message.');
  for (const m of value) {
    check(isObject(m), 'Expected a message object.');
    switch (m.role) {
      case 'system':
      case 'developer':
      case 'user':
        check(
          typeof m.content === 'string' ||
            (Array.isArray(m.content) && m.content.length && m.content.every(validPart)),
          'Expected text or content parts.',
        );
        break;
      case 'assistant':
        check(
          typeof m.content === 'string' ||
            (m.content == null && Array.isArray(m.tool_calls) && m.tool_calls.length),
          'Expected assistant content or tool calls.',
        );
        if (m.tool_calls !== undefined)
          check(
            Array.isArray(m.tool_calls) &&
              m.tool_calls.every(
                (call) =>
                  isObject(call) &&
                  nonempty(call.id) &&
                  call.type === 'function' &&
                  isObject(call.function) &&
                  nonempty(call.function.name) &&
                  typeof call.function.arguments === 'string',
              ),
            'Invalid assistant tool call.',
          );
        break;
      case 'tool':
        check(
          nonempty(m.tool_call_id) && typeof m.content === 'string',
          'Tool results need tool_call_id and text content.',
        );
        break;
      default:
        check(false, 'Invalid message role.');
    }
  }
}
function chat(r: JsonObject) {
  messages(r.messages);
  if (r.tools !== undefined)
    check(
      Array.isArray(r.tools) &&
        r.tools.every(
          (t) =>
            isObject(t) &&
            t.type === 'function' &&
            isObject(t.function) &&
            nonempty(t.function.name) &&
            (t.function.parameters === undefined || isObject(t.function.parameters)),
        ),
      'Invalid function tools.',
    );
  if (r.tool_choice !== undefined) {
    const choice = r.tool_choice;
    check(
      choice === 'none' ||
        choice === 'auto' ||
        choice === 'required' ||
        (isObject(choice) &&
          choice.type === 'function' &&
          isObject(choice.function) &&
          nonempty(choice.function.name)),
      'Invalid tool_choice.',
    );
    if (choice === 'required' || isObject(choice))
      check(Array.isArray(r.tools) && r.tools.length, 'tool_choice needs tools.');
  }
}

function responseFormat(format: unknown) {
  if (format !== undefined)
    check(
      isObject(format) &&
        (format.type === 'text' ||
          format.type === 'json_object' ||
          (format.type === 'json_schema' &&
            isObject(format.json_schema) &&
            nonempty(format.json_schema.name) &&
            isObject(format.json_schema.schema))),
      'Invalid response_format.',
    );
}

export function validateRequest(op: Operation, value: unknown): asserts value is ModelRequest {
  check(isObject(value) && nonempty(value.model), 'A model name is required.');
  const r = value;
  if (r.stream !== undefined)
    check(
      typeof r.stream === 'boolean' && ['chat', 'text', 'responses'].includes(op),
      'Invalid stream setting.',
    );
  if (r.stream_options !== undefined)
    check(
      r.stream &&
        isObject(r.stream_options) &&
        (r.stream_options.include_usage === undefined ||
          typeof r.stream_options.include_usage === 'boolean') &&
        (r.stream_options.continuous_usage_stats === undefined ||
          typeof r.stream_options.continuous_usage_stats === 'boolean'),
      'stream_options requires a streaming request.',
    );
  if (r.return_token_ids !== undefined) {
    check(typeof r.return_token_ids === 'boolean', 'return_token_ids must be a boolean.');
  }
  for (const key of [
    'n',
    'max_tokens',
    'max_completion_tokens',
    'max_output_tokens',
    'dimensions',
    'top_n',
  ]) {
    const n = r[key];
    if (n !== undefined)
      check(
        typeof n === 'number' && Number.isSafeInteger(n) && n > 0,
        key + ' must be a positive integer.',
      );
  }
  for (const key of ['temperature', 'top_p', 'frequency_penalty', 'presence_penalty', 'seed']) {
    if (r[key] !== undefined) check(Number.isFinite(r[key]), key + ' must be a number.');
  }
  if (r.stop != null)
    check(
      typeof r.stop === 'string' || (Array.isArray(r.stop) && r.stop.every((s) => typeof s === 'string')),
      'Invalid stop sequences.',
    );
  if (r.extra_body !== undefined) check(isObject(r.extra_body), 'Expected extra_body to be an object.');
  if (r.timeout !== undefined)
    check(
      typeof r.timeout === 'number' && Number.isFinite(r.timeout) && r.timeout > 0 && r.timeout <= 2147483,
      'timeout must be a positive number of seconds up to 2147483.',
    );
  if (r.num_retries !== undefined)
    check(
      typeof r.num_retries === 'number' && Number.isSafeInteger(r.num_retries) && r.num_retries >= 0,
      'num_retries must be a nonnegative integer.',
    );
  switch (op) {
    case 'chat':
      chat(r);
      responseFormat(r.response_format);
      break;
    case 'text':
      check(validInput(r.prompt), 'Expected a prompt.');
      responseFormat(r.response_format);
      break;
    case 'embedding':
      check(validInput(r.input), 'Expected embedding text or token IDs.');
      check(
        r.encoding_format === undefined || r.encoding_format === 'float' || r.encoding_format === 'base64',
        'Invalid embedding encoding_format.',
      );
      break;
    case 'responses':
      check(
        typeof r.input === 'string' || (Array.isArray(r.input) && r.input.every(isObject)),
        'Expected response input.',
      );
      break;
    case 'moderation':
      check(
        typeof r.input === 'string' ||
          (Array.isArray(r.input) &&
            r.input.length &&
            r.input.every((v) => typeof v === 'string' || validPart(v))),
        'Expected moderation input.',
      );
      break;
    case 'image':
      check(nonempty(r.prompt), 'Expected an image prompt.');
      break;
    case 'rerank':
      check(
        r.return_documents === undefined || typeof r.return_documents === 'boolean',
        'Expected return_documents to be a boolean.',
      );
      check(
        nonempty(r.query) &&
          Array.isArray(r.documents) &&
          r.documents.length &&
          r.documents.every((v) => typeof v === 'string'),
        'Expected query and documents.',
      );
      break;
  }
}

export function streaming(req: ModelRequest): boolean {
  return 'stream' in req && req.stream === true;
}
