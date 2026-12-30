import {
  type Completion,
  type CompletionRequest,
  type CompletionStream,
  type CompletionChunk,
  type ModelResponse,
  type ResponseEvent,
  type TextCompletion,
  type Deployment,
  LiteLLM,
  Router,
  completion,
  embedding,
  embeddingMatrix,
  type EmbeddingMatrix,
  textCompletion,
  responses,
  collectStream,
  collectTextStream,
  streamChunkBuilder,
  batchCompletion,
  completionCost,
  getLLMProvider,
} from 'litellm-typescript';
import { startProxy, parseConfig, type ProxyOptions } from 'litellm-typescript/proxy';

declare function expectType<T>(x: T): void;
const request = { model: 'demo', messages: [{ role: 'user', content: 'Hello' }] } as const;
const sdk = new LiteLLM({ timeout: 10 });
expectType<Completion>(await completion(request));
expectType<Completion>(await sdk.chat.completions.create({ ...request, stream: false }));
expectType<CompletionStream>(await sdk.completion({ ...request, stream: true }));
declare const dynamic: CompletionRequest;
expectType<Completion | CompletionStream>(await completion(dynamic));
declare const stream: boolean;
expectType<Completion | CompletionStream>(await completion({ ...request, stream }));
const vector = await embedding({ model: 'embed', input: ['a', 'b'] });
expectType<number[]>(vector.data[0]!.embedding);
const packed = await sdk.embedding({ model: 'ollama/tiny', input: [[1], [2]], encoding_format: 'base64' });
expectType<EmbeddingMatrix>(embeddingMatrix(packed));
expectType<Float32Array>(embeddingMatrix(vector, { out: new Float32Array(8) }).data);
// @ts-expect-error Float32 output uses one four-byte component per slot.
embeddingMatrix(packed, { out: new Uint8Array(8) });
expectType<string>(
  (await sdk.embeddings.create({ model: 'embed', input: 'a', encoding_format: 'base64' })).data[0]!
    .embedding,
);
expectType<number>(completionCost(vector, { input_cost_per_token: 0, output_cost_per_token: 0 }));
expectType<AsyncIterable<TextCompletion>>(
  await textCompletion({ model: 'test', prompt: 'example', stream: true }),
);
expectType<AsyncIterable<ResponseEvent>>(
  await responses({ model: 'test', input: 'example', stream: true }),
);
expectType<ModelResponse>(await responses({ model: 'test', input: 'example' }));
expectType<Completion[]>(await batchCompletion([request]));
expectType<(Completion | Error)[]>(await batchCompletion([request], { returnExceptions: true }));
const models: Deployment[] = [{ model_name: 'demo', litellm_params: { model: 'ollama/local' } }];
const router = new Router({ model_list: models, routing_strategy: 'least-busy' });
const chunks = await router.completion({ ...request, stream: true });
expectType<AsyncIterable<CompletionChunk>>(chunks);
const response = await collectStream(chunks);
expectType<number[] | undefined | null>(response.choices[0]?.logprobs?.content?.[0]?.bytes);
const text = await collectTextStream(
  await textCompletion({
    model: 'ollama/tiny',
    prompt: 'example',
    response_format: { type: 'json_object' },
    stream: true,
    logprobs: 2,
  }),
);
expectType<TextCompletion>(text);
expectType<number[] | undefined>(text.choices[0]?.logprobs?.text_offset);
expectType<number[] | undefined>(text.choices[0]?.token_ids);
expectType<Completion>(streamChunkBuilder([]));
expectType<Completion>(
  await router.completion({ ...request, messages: [...request.messages, response.choices[0]!.message] }),
);
expectType<string>(getLLMProvider('openai/example').provider);
const options: ProxyOptions = parseConfig('');
const server = await startProxy({ ...options, port: 0 });
await server.close();
// @ts-expect-error a tool result needs a call ID
await completion({ ...request, messages: [{ role: 'tool', content: 'ok' }] });
// @ts-expect-error an embedding is a vector unless base64 was requested
expectType<string>(vector.data[0]!.embedding);
// @ts-expect-error streams have an async iterator
expectType<Completion>(await completion({ ...request, stream: true }));
// @ts-expect-error a provider call needs messages
await completion({ model: 'test' });
// @ts-expect-error batch requests use full responses
await batchCompletion([{ ...request, stream: true }]);
