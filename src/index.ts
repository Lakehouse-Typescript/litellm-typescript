export type * from './types.js';
export { embeddingMatrix, type EmbeddingMatrix } from './vectors.js';
export {
  LiteLLM,
  completion,
  embedding,
  textCompletion,
  responses,
  moderation,
  imageGeneration,
  rerank,
  batchCompletion,
  type BatchOptions,
} from './client.js';
export {
  LiteLLMError,
  AuthenticationError,
  BadRequestError,
  PermissionDeniedError,
  NotFoundError,
  Timeout,
  RateLimitError,
  APIConnectionError,
  InvalidResponseError,
  ContextWindowExceededError,
  ServiceUnavailableError,
} from './errors.js';
export { getLLMProvider, providers, type Provider } from './transport.js';
export { collectStream, collectTextStream, streamChunkBuilder } from './stream.js';
export {
  Router,
  type Deployment,
  type RouterSettings,
  type RouterOptions,
  type RoutingEvent,
  type RoutingStrategy,
  type Fallbacks,
  type RouteContext,
} from './router.js';
export { costPerToken, completionCost, getUsage, type Pricing } from './usage.js';
export {
  startProxy,
  loadConfig,
  parseConfig,
  type ProxyOptions,
  type KeyPolicy,
  type VirtualKey,
} from './proxy.js';
