import { check, expectResponse, isObject } from '../errors.js';
import type { CompletionRequest, Delta, EmbeddingRequest, JsonObject, ToolCall } from '../types.js';
import {
  argumentsOf,
  assistant,
  Chat,
  dataImage,
  embeddings,
  isCount,
  partsOf,
  records,
  stops,
  textInputs,
  toolCall,
  usage,
  type Plan,
} from './common.js';

export function ollamaEmbedding(model: string, req: EmbeddingRequest): Plan {
  textInputs(req);
  return {
    path: 'api/embed',
    body: { model, input: req.input, dimensions: req.dimensions },
    parse: (data) => embeddings(model, req, data.embeddings, data.prompt_eval_count),
  };
}

function messages(req: CompletionRequest) {
  const names = new Map<string, string>();
  return req.messages.map((m) => {
    const images: string[] = [];
    let content = '';
    for (const p of partsOf(m)) {
      if (p.type === 'text') content += p.text;
      else {
        const image = dataImage(p.image_url.url);
        check(image, 'Ollama images require a base64 data URL.');
        images.push(image.data);
      }
    }
    const tool_calls =
      m.role === 'assistant'
        ? m.tool_calls?.map((call) => {
            names.set(call.id, call.function.name);
            return { function: { name: call.function.name, arguments: argumentsOf(call) } };
          })
        : undefined;
    return {
      role: m.role === 'developer' ? 'system' : m.role,
      content,
      tool_calls,
      ...(images.length && { images }),
      ...(m.role === 'tool' && { tool_name: m.name ?? names.get(m.tool_call_id) }),
    };
  });
}
function message(data: JsonObject) {
  expectResponse(isObject(data.message));
  const { content, thinking, tool_calls } = data.message;
  expectResponse(content == null || typeof content === 'string');
  const calls: ToolCall[] = records(tool_calls ?? []).map((t) => {
    expectResponse(isObject(t.function));
    return toolCall(t.id, t.function.name, t.function.arguments);
  });
  return assistant(content ?? '', calls, typeof thinking === 'string' ? thinking : undefined);
}
function finish(data: JsonObject, tools: boolean) {
  return tools ? 'tool_calls' : data.done_reason === 'length' ? 'length' : 'stop';
}
export function ollama(model: string, req: CompletionRequest): Plan {
  const format = req.response_format;
  return {
    path: 'api/chat',
    ndjson: true,
    body: {
      model,
      messages: messages(req),
      stream: req.stream ?? false,
      tools: req.tool_choice === 'none' ? undefined : req.tools,
      tool_choice: req.tool_choice === 'none' ? undefined : req.tool_choice,
      parallel_tool_calls: req.parallel_tool_calls,
      format:
        format?.type === 'json_object'
          ? 'json'
          : format?.type === 'json_schema'
            ? format.json_schema.schema
            : undefined,
      options: {
        temperature: req.temperature,
        top_p: req.top_p,
        seed: req.seed,
        stop: stops(req),
        num_predict: req.max_completion_tokens ?? req.max_tokens,
        frequency_penalty: req.frequency_penalty,
        presence_penalty: req.presence_penalty,
      },
    },
    parse(data) {
      const msg = message(data);
      return new Chat(model).full(
        msg,
        finish(data, !!msg.tool_calls),
        isCount(data.prompt_eval_count) && isCount(data.eval_count)
          ? usage(data.prompt_eval_count, data.eval_count)
          : undefined,
      );
    },
    async *stream(events) {
      const chat = new Chat(model);
      let nextCall = 0;
      for await (const event of events) {
        const delta: Delta = {};
        if (event.message != null) {
          const msg = message(event);
          if (msg.content) delta.content = msg.content;
          if (msg.reasoning_content) delta.reasoning_content = msg.reasoning_content;
          if (msg.tool_calls)
            delta.tool_calls = msg.tool_calls.map((call) => ({ ...call, index: nextCall++ }));
        }
        if (Object.keys(delta).length) yield chat.chunk(delta);
        if (event.done === true) {
          yield chat.chunk({}, finish(event, nextCall > 0));
          if (
            req.stream_options?.include_usage &&
            isCount(event.prompt_eval_count) &&
            isCount(event.eval_count)
          )
            yield chat.totals(usage(event.prompt_eval_count, event.eval_count));
          return;
        }
      }
      expectResponse(false, 'Ollama stream ended before done.');
    },
  };
}
