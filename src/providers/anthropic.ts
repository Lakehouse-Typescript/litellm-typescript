import { check, expectResponse, isObject } from '../errors.js';
import type { CompletionRequest, JsonObject, ToolCall, Usage } from '../types.js';
import {
  argumentsOf,
  assistant,
  Chat,
  count,
  isCount,
  dataImage,
  partsOf,
  records,
  stops,
  toolCall,
  usage,
  type Plan,
} from './common.js';

function conversation(req: CompletionRequest) {
  const system: JsonObject[] = [];
  const messages: { role: string; content: JsonObject[] }[] = [];
  for (const m of req.messages) {
    const content: JsonObject[] = [];
    if (m.role === 'tool') {
      content.push({ type: 'tool_result', tool_use_id: m.tool_call_id, content: m.content });
    } else {
      for (const p of partsOf(m)) {
        if (p.type === 'text') {
          if (p.text) content.push({ type: 'text', text: p.text });
        } else {
          const url = p.image_url.url,
            image = dataImage(url);
          content.push({
            type: 'image',
            source: image
              ? { type: 'base64', media_type: image.mimeType, data: image.data }
              : { type: 'url', url },
          });
        }
      }
    }
    if (m.role === 'system' || m.role === 'developer') {
      check(
        content.every((p) => p.type === 'text'),
        'Anthropic system messages require text.',
      );
      system.push(...content);
      continue;
    }
    if (m.role === 'assistant')
      for (const call of m.tool_calls ?? []) {
        content.push({ type: 'tool_use', id: call.id, name: call.function.name, input: argumentsOf(call) });
      }
    const role = m.role === 'assistant' ? 'assistant' : 'user';
    const last = messages.at(-1);
    if (last?.role === role) last.content.push(...content);
    else messages.push({ role, content });
  }
  return { messages, system: system.length ? system : undefined };
}
function toolChoice(req: CompletionRequest) {
  const choice = req.tool_choice;
  if (!choice && req.parallel_tool_calls == null) return;
  if (choice === 'none') return { type: 'none' };
  return {
    ...(typeof choice === 'object'
      ? { type: 'tool', name: choice.function.name }
      : { type: choice === 'required' ? 'any' : 'auto' }),
    ...(req.parallel_tool_calls != null && { disable_parallel_tool_use: !req.parallel_tool_calls }),
  };
}
function tokens(data: unknown): Usage | undefined {
  if (!isObject(data) || !isCount(data.input_tokens) || !isCount(data.output_tokens)) return;
  const cached = count(data.cache_read_input_tokens),
    written = count(data.cache_creation_input_tokens);
  const result = usage(count(data.input_tokens) + cached + written, data.output_tokens);
  if (cached || written)
    result.prompt_tokens_details = { cached_tokens: cached, cache_creation_tokens: written };
  return result;
}
function finish(reason: unknown) {
  switch (reason) {
    case 'tool_use':
      return 'tool_calls';
    case 'max_tokens':
    case 'model_context_window_exceeded':
      return 'length';
    case 'refusal':
      return 'content_filter';
    default:
      return 'stop';
  }
}
export function anthropic(model: string, req: CompletionRequest): Plan {
  const format = req.response_format;
  check(format?.type !== 'json_object', 'Use a JSON schema for Anthropic structured output.');
  return {
    path: 'v1/messages',
    headers: { 'anthropic-version': req.api_version ?? '2023-06-01' },
    body: {
      model,
      ...conversation(req),
      stream: req.stream ?? false,
      max_tokens: req.max_completion_tokens ?? req.max_tokens ?? 4096,
      temperature: req.temperature,
      top_p: req.top_p,
      stop_sequences: stops(req),
      tools: req.tools?.map(({ function: fn }) => ({
        name: fn.name,
        description: fn.description,
        input_schema: fn.parameters ?? { type: 'object', properties: {} },
        strict: fn.strict,
      })),
      tool_choice: toolChoice(req),
      output_config:
        format?.type === 'json_schema'
          ? { format: { type: 'json_schema', schema: format.json_schema.schema } }
          : undefined,
    },
    parse(data) {
      let text = '',
        thinking = '';
      const calls: ToolCall[] = [];
      for (const block of records(data.content)) {
        if (block.type === 'text' && typeof block.text === 'string') text += block.text;
        if (block.type === 'thinking' && typeof block.thinking === 'string') thinking += block.thinking;
        if (block.type === 'tool_use') calls.push(toolCall(block.id, block.name, block.input));
      }
      return new Chat(model, data.id).full(
        assistant(text, calls, thinking),
        finish(data.stop_reason),
        tokens(data.usage),
      );
    },
    async *stream(events) {
      let chat = new Chat(model);
      let nextCall = 0,
        reason: unknown;
      const counts: JsonObject = {};
      const calls = new Map<number, { index: number; hasInput: boolean }>();
      for await (const event of events) {
        const index = count(event.index);
        if (event.type === 'message_start' && isObject(event.message)) {
          chat = new Chat(model, event.message.id);
          if (isObject(event.message.usage)) Object.assign(counts, event.message.usage);
        } else if (event.type === 'content_block_start' && isObject(event.content_block)) {
          const block = event.content_block;
          if (block.type === 'tool_use') {
            const call = toolCall(block.id, block.name, block.input);
            const hasInput = isObject(block.input) && Object.keys(block.input).length > 0;
            if (!hasInput) call.function.arguments = '';
            calls.set(index, { index: nextCall, hasInput });
            yield chat.chunk({ tool_calls: [{ ...call, index: nextCall++ }] });
          } else if (block.type === 'text' && typeof block.text === 'string' && block.text)
            yield chat.chunk({ content: block.text });
        } else if (event.type === 'content_block_delta' && isObject(event.delta)) {
          const d = event.delta;
          if (d.type === 'text_delta' && typeof d.text === 'string') yield chat.chunk({ content: d.text });
          if (d.type === 'thinking_delta' && typeof d.thinking === 'string')
            yield chat.chunk({ reasoning_content: d.thinking });
          if (d.type === 'input_json_delta') {
            const call = calls.get(index);
            expectResponse(call && typeof d.partial_json === 'string');
            if (d.partial_json) call.hasInput = true;
            yield chat.chunk({
              tool_calls: [{ index: call.index, function: { arguments: d.partial_json } }],
            });
          }
        } else if (event.type === 'content_block_stop') {
          const call = calls.get(index);
          if (call && !call.hasInput)
            yield chat.chunk({ tool_calls: [{ index: call.index, function: { arguments: '{}' } }] });
          calls.delete(index);
        } else if (event.type === 'message_delta') {
          if (isObject(event.delta)) reason = event.delta.stop_reason ?? reason;
          if (isObject(event.usage)) Object.assign(counts, event.usage);
        } else if (event.type === 'message_stop') {
          yield chat.chunk({}, finish(reason));
          const report = tokens(counts);
          if (report && req.stream_options?.include_usage) yield chat.totals(report);
          return;
        }
      }
      expectResponse(false, 'Anthropic stream ended before message_stop.');
    },
  };
}
