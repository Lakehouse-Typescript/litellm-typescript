import { check, expectResponse, isObject } from '../errors.js';
import type { CompletionRequest, EmbeddingRequest, JsonObject, ToolCall, Usage } from '../types.js';
import {
  argumentsOf,
  assistant,
  Chat,
  count,
  isCount,
  dataImage,
  embeddings,
  partsOf,
  records,
  stops,
  textInputs,
  toolCall,
  usage,
  type Plan,
} from './common.js';

export function geminiEmbedding(model: string, req: EmbeddingRequest): Plan {
  const path = 'models/' + encodeURIComponent(model);
  return {
    path: path + ':batchEmbedContents',
    body: {
      requests: textInputs(req).map((text) => ({
        model: 'models/' + model,
        content: { parts: [{ text }] },
        outputDimensionality: req.dimensions,
      })),
    },
    parse(data) {
      return embeddings(
        model,
        req,
        records(data.embeddings).map((v) => v.values),
        undefined,
      );
    },
  };
}

function conversation(req: CompletionRequest) {
  const system: JsonObject[] = [];
  const contents: { role: string; parts: JsonObject[] }[] = [];
  const names = new Map<string, string>();
  for (const m of req.messages) {
    const parts: JsonObject[] = [];
    if (m.role === 'tool') {
      const name = m.name ?? names.get(m.tool_call_id);
      check(name, 'A Gemini tool result needs its preceding call or a tool name.');
      let response: unknown = m.content;
      try {
        response = JSON.parse(m.content);
      } catch {
        /* Plain text tool result. */
      }
      parts.push({
        functionResponse: {
          name,
          id: m.tool_call_id,
          response: isObject(response) ? response : { result: response },
        },
      });
    } else {
      for (const p of partsOf(m)) {
        if (p.type === 'text') parts.push({ text: p.text });
        else {
          const image = dataImage(p.image_url.url);
          parts.push(image ? { inlineData: image } : { fileData: { fileUri: p.image_url.url } });
        }
      }
      if (m.role === 'assistant')
        for (const call of m.tool_calls ?? []) {
          names.set(call.id, call.function.name);
          parts.push({
            functionCall: { name: call.function.name, id: call.id, args: argumentsOf(call) },
            thoughtSignature: call.thought_signature,
          });
        }
    }
    if (m.role === 'system' || m.role === 'developer') {
      system.push(...parts);
      continue;
    }
    const role = m.role === 'assistant' ? 'model' : 'user';
    const last = contents.at(-1);
    if (last?.role === role) last.parts.push(...parts);
    else contents.push({ role, parts });
  }
  return { contents, systemInstruction: system.length ? { parts: system } : undefined };
}
function tokens(u: unknown): Usage | undefined {
  if (!isObject(u) || !isCount(u.promptTokenCount)) return;
  const reasoning = count(u.thoughtsTokenCount);
  const result = usage(u.promptTokenCount, count(u.candidatesTokenCount) + reasoning);
  if (u.totalTokenCount != null) result.total_tokens = count(u.totalTokenCount);
  if (reasoning) result.completion_tokens_details = { reasoning_tokens: reasoning };
  if (u.cachedContentTokenCount)
    result.prompt_tokens_details = { cached_tokens: count(u.cachedContentTokenCount) };
  return result;
}
function finish(reason: unknown, tools: boolean) {
  if (reason === 'MAX_TOKENS') return 'length';
  if (reason && reason !== 'STOP') return 'content_filter';
  return tools ? 'tool_calls' : 'stop';
}
function candidate(c: JsonObject) {
  let text = '',
    thinking = '';
  const calls: ToolCall[] = [];
  for (const part of records(isObject(c.content) ? (c.content.parts ?? []) : [])) {
    if (typeof part.text === 'string') {
      if (part.thought) thinking += part.text;
      else text += part.text;
    }
    if (isObject(part.functionCall)) {
      const fn = part.functionCall;
      const call = toolCall(fn.id, fn.name, fn.args);
      if (typeof part.thoughtSignature === 'string') call.thought_signature = part.thoughtSignature;
      calls.push(call);
    }
  }
  return assistant(text, calls, thinking);
}
function candidates(data: JsonObject) {
  if (isObject(data.promptFeedback) && data.promptFeedback.blockReason)
    return [{ finishReason: 'SAFETY' }] as JsonObject[];
  return records(data.candidates ?? []);
}
export function gemini(model: string, req: CompletionRequest): Plan {
  const choice = req.tool_choice,
    format = req.response_format;
  const toolConfig = choice && {
    functionCallingConfig: {
      mode: choice === 'auto' ? 'AUTO' : choice === 'none' ? 'NONE' : 'ANY',
      allowedFunctionNames: typeof choice === 'object' ? [choice.function.name] : undefined,
    },
  };
  return {
    path:
      'models/' +
      encodeURIComponent(model) +
      (req.stream ? ':streamGenerateContent?alt=sse' : ':generateContent'),
    body: {
      ...conversation(req),
      generationConfig: {
        temperature: req.temperature,
        topP: req.top_p,
        maxOutputTokens: req.max_completion_tokens ?? req.max_tokens,
        stopSequences: stops(req),
        seed: req.seed,
        candidateCount: req.n,
        frequencyPenalty: req.frequency_penalty,
        presencePenalty: req.presence_penalty,
        responseMimeType: format && format.type !== 'text' ? 'application/json' : undefined,
        responseJsonSchema: format?.type === 'json_schema' ? format.json_schema.schema : undefined,
      },
      tools: req.tools?.length
        ? [
            {
              functionDeclarations: req.tools.map(({ function: fn }) => ({
                name: fn.name,
                description: fn.description,
                parametersJsonSchema: fn.parameters,
              })),
            },
          ]
        : undefined,
      toolConfig,
    },
    parse(data) {
      const choices = candidates(data).map((c, i) => {
        const message = candidate(c);
        return {
          index: c.index == null ? i : count(c.index),
          message,
          finish_reason: finish(c.finishReason, !!message.tool_calls),
        };
      });
      expectResponse(choices.length);
      return {
        ...new Chat(model, data.responseId).full(choices[0]!.message, 'stop', tokens(data.usageMetadata)),
        choices,
      };
    },
    async *stream(events) {
      let chat: Chat | undefined, totals: Usage | undefined;
      const calls = new Map<number, number>(),
        finished = new Set<number>();
      for await (const event of events) {
        chat ??= new Chat(model, event.responseId);
        if (event.usageMetadata) totals = tokens(event.usageMetadata);
        for (const [i, c] of candidates(event).entries()) {
          const index = c.index == null ? i : count(c.index);
          const msg = candidate(c);
          let next = calls.get(index) ?? 0;
          const tool_calls = msg.tool_calls?.map((call) => ({ ...call, index: next++ }));
          calls.set(index, next);
          if (msg.content || msg.reasoning_content || tool_calls)
            yield chat.chunk(
              { content: msg.content, reasoning_content: msg.reasoning_content, tool_calls },
              null,
              index,
            );
          if (c.finishReason) {
            finished.add(index);
            yield chat.chunk({}, finish(c.finishReason, next > 0), index);
          }
        }
      }
      expectResponse(
        chat && finished.size && finished.size === calls.size,
        'Gemini stream ended before finishReason.',
      );
      if (totals && req.stream_options?.include_usage) yield chat.totals(totals);
    },
  };
}
