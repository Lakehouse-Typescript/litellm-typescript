import { check, expectResponse, LiteLLMError } from './errors.js';
import { attempt, backoff } from './transport.js';
import { streaming, validateRequest } from './validation.js';
import type {
  CompletionRequest,
  Completion,
  CompletionChunk,
  EmbeddingRequest,
  EmbeddingResponse,
  TextCompletionRequest,
  TextCompletion,
  ResponsesRequest,
  ResponseEvent,
  ModelResponse,
  ModerationRequest,
  ModerationResponse,
  ImageRequest,
  ImageResponse,
  RerankRequest,
  RerankResponse,
  Operation,
  ConnectionOptions,
  ModelRequest,
  ModelResult,
  StreamResult,
  VectorResult,
} from './types.js';

export interface BatchOptions {
  maxConcurrency?: number;
  returnExceptions?: boolean;
}

export abstract class ModelClient {
  protected abstract execute(op: Operation, request: ModelRequest): AsyncGenerator<ModelResult>;
  protected async call<T>(op: Operation, req: ModelRequest): Promise<T> {
    validateRequest(op, req);
    const results = this.execute(op, req);
    if (streaming(req)) return results as T;
    let value;
    for await (const item of results) value = item;
    expectResponse(value);
    return value as T;
  }
  completion<R extends CompletionRequest>(
    request: R,
  ): Promise<StreamResult<R, Completion, CompletionChunk>> {
    return this.call('chat', request);
  }
  embedding<R extends EmbeddingRequest>(request: R): Promise<EmbeddingResponse<VectorResult<R>>> {
    return this.call('embedding', request);
  }
  textCompletion<R extends TextCompletionRequest>(
    request: R,
  ): Promise<StreamResult<R, TextCompletion, TextCompletion>> {
    return this.call('text', request);
  }
  responses<R extends ResponsesRequest>(
    request: R,
  ): Promise<StreamResult<R, ModelResponse, ResponseEvent>> {
    return this.call('responses', request);
  }
  moderation(request: ModerationRequest): Promise<ModerationResponse> {
    return this.call('moderation', request);
  }
  imageGeneration(request: ImageRequest): Promise<ImageResponse> {
    return this.call('image', request);
  }
  rerank(request: RerankRequest): Promise<RerankResponse> {
    return this.call('rerank', request);
  }
  batchCompletion(
    requests: readonly (CompletionRequest & { stream?: false })[],
    options?: BatchOptions & { returnExceptions?: false },
  ): Promise<Completion[]>;
  batchCompletion(
    requests: readonly (CompletionRequest & { stream?: false })[],
    options: BatchOptions,
  ): Promise<(Completion | Error)[]>;
  async batchCompletion(
    requests: readonly (CompletionRequest & { stream?: false })[],
    options: BatchOptions = {},
  ): Promise<(Completion | Error)[]> {
    const limit = options.maxConcurrency ?? 8;
    check(Number.isSafeInteger(limit) && limit > 0, 'maxConcurrency must be a positive integer.');
    check(
      requests.every((r) => !r.stream),
      'Use complete responses for batchCompletion.',
    );
    const results: (Completion | Error)[] = [];
    let next = 0;
    async function worker(client: ModelClient) {
      while (next < requests.length) {
        const index = next++;
        try {
          results[index] = await client.completion(requests[index]!);
        } catch (error) {
          if (!options.returnExceptions) {
            next = requests.length;
            throw error;
          }
          results[index] = error instanceof Error ? error : new Error(String(error));
        }
      }
    }
    await Promise.all(Array.from({ length: Math.min(requests.length, limit) }, () => worker(this)));
    return results;
  }
  readonly chat = { completions: { create: this.completion.bind(this) } };
  readonly embeddings = { create: this.embedding.bind(this) };
}

export class LiteLLM extends ModelClient {
  constructor(private readonly defaults: ConnectionOptions = {}) {
    super();
  }
  protected async *execute(op: Operation, request: ModelRequest) {
    const req = { ...this.defaults, ...request };
    validateRequest(op, req);
    for (let retry = 0; ; retry++) {
      let delivered = false;
      try {
        for await (const item of attempt(op, req)) {
          delivered = true;
          yield item;
        }
        return;
      } catch (error) {
        if (
          delivered ||
          retry >= (req.num_retries ?? 0) ||
          !(error instanceof LiteLLMError) ||
          !error.retryable
        )
          throw error;
        if (!(await backoff(error, retry, req.signal))) throw error;
      }
    }
  }
}
const client = new LiteLLM();
export const completion = client.completion.bind(client);
export const embedding = client.embedding.bind(client);
export const textCompletion = client.textCompletion.bind(client);
export const responses = client.responses.bind(client);
export const moderation = client.moderation.bind(client);
export const imageGeneration = client.imageGeneration.bind(client);
export const rerank = client.rerank.bind(client);
export const batchCompletion = client.batchCompletion.bind(client);
