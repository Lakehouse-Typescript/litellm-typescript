export type JsonObject = Record<string, unknown>;
export type Operation = 'chat' | 'embedding' | 'text' | 'responses' | 'moderation' | 'image' | 'rerank';

export interface ConnectionOptions {
  api_base?: string;
  api_key?: string;
  api_version?: string;
  custom_llm_provider?: string;
  extra_headers?: Record<string, string>;
  /** Per-attempt timeout in seconds, including reading the response. */
  timeout?: number;
  num_retries?: number;
  fetch?: typeof globalThis.fetch;
  signal?: AbortSignal;
}

export interface RequestOptions extends ConnectionOptions {
  model: string;
  user?: string;
  extra_body?: JsonObject;
}

export type ContentPart =
  | { type: 'text'; text: string }
  | { type: 'image_url'; image_url: { url: string; detail?: 'auto' | 'high' | 'low' } };

export interface Tool {
  type: 'function';
  function: { name: string; description?: string; parameters?: JsonObject; strict?: boolean };
}
export interface ToolCall {
  id: string;
  type: 'function';
  function: { name: string; arguments: string };
  /** Gemini thought signature, preserved for subsequent turns. */
  thought_signature?: string;
}
export type Message =
  | { role: 'system' | 'developer' | 'user'; content: string | readonly ContentPart[]; name?: string }
  | {
      role: 'assistant';
      content?: string | null;
      tool_calls?: readonly ToolCall[];
      reasoning_content?: string;
      name?: string;
    }
  | { role: 'tool'; content: string; tool_call_id: string; name?: string };

export interface AssistantMessage {
  role: 'assistant';
  content: string | null;
  tool_calls?: ToolCall[];
  reasoning_content?: string;
  refusal?: string | null;
}

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  prompt_tokens_details?: { cached_tokens?: number; cache_creation_tokens?: number };
  completion_tokens_details?: { reasoning_tokens?: number };
}

export interface TokenScore {
  token: string;
  bytes?: number[] | null;
  logprob: number;
}
export interface ChatTokenLogprob extends TokenScore {
  top_logprobs: TokenScore[];
}
export interface ChatLogprobs {
  content?: ChatTokenLogprob[] | null;
  refusal?: ChatTokenLogprob[] | null;
}
export interface TextLogprobs {
  tokens?: string[];
  token_logprobs?: (number | null)[];
  top_logprobs?: (Record<string, number> | null)[];
  text_offset?: number[];
}
export interface ChoiceMetadata {
  index: number;
  finish_reason: string | null;
  stop_reason?: string | number | null;
  token_ids?: number[];
  prompt_token_ids?: number[];
}
export interface ChatChoice extends ChoiceMetadata {
  logprobs?: ChatLogprobs | null;
}

export interface Completion {
  id: string;
  object: 'chat.completion';
  created: number;
  model: string;
  choices: (ChatChoice & { message: AssistantMessage })[];
  prompt_token_ids?: number[];
  usage?: Usage;
}
export interface Delta {
  role?: 'assistant';
  content?: string | null;
  refusal?: string | null;
  reasoning_content?: string;
  tool_calls?: {
    index: number;
    id?: string;
    type?: 'function';
    function?: Partial<ToolCall['function']>;
    thought_signature?: string;
  }[];
}
export interface CompletionChunk {
  id: string;
  object: 'chat.completion.chunk';
  created: number;
  model: string;
  choices: (ChatChoice & { delta: Delta })[];
  prompt_token_ids?: number[];
  usage?: Usage | null;
}
export type CompletionStream = AsyncGenerator<CompletionChunk, void, unknown>;

interface GenerationOptions extends RequestOptions {
  stream?: boolean;
  stream_options?: { include_usage?: boolean; continuous_usage_stats?: boolean };
  /** Request prompt and output token IDs from compatible servers such as vLLM. */
  return_token_ids?: boolean;
  temperature?: number;
  max_tokens?: number;
  top_p?: number;
  stop?: string | readonly string[] | null;
  seed?: number;
  n?: number;
  presence_penalty?: number;
  frequency_penalty?: number;
  logit_bias?: Record<string, number>;
}

export interface CompletionRequest extends GenerationOptions {
  messages: readonly Message[];
  max_completion_tokens?: number;
  tools?: readonly Tool[];
  tool_choice?: 'auto' | 'none' | 'required' | { type: 'function'; function: { name: string } };
  parallel_tool_calls?: boolean;
  response_format?:
    | { type: 'text' | 'json_object' }
    | {
        type: 'json_schema';
        json_schema: { name: string; schema: JsonObject; strict?: boolean; description?: string };
      };
  logprobs?: boolean;
  top_logprobs?: number;
  reasoning_effort?: string;
  store?: boolean;
  metadata?: Record<string, string>;
}

export interface EmbeddingRequest extends RequestOptions {
  input: string | readonly string[] | readonly number[] | readonly (readonly number[])[];
  dimensions?: number;
  encoding_format?: 'float' | 'base64';
}
export interface EmbeddingResponse<T = number[] | string> {
  object: 'list';
  model: string;
  data: { object: 'embedding'; index: number; embedding: T }[];
  usage?: { prompt_tokens: number; total_tokens: number };
}

export interface TextCompletionRequest extends GenerationOptions {
  prompt: string | readonly string[] | readonly number[] | readonly (readonly number[])[];
  suffix?: string;
  logprobs?: number;
  response_format?: CompletionRequest['response_format'];
  echo?: boolean;
}
export interface TextCompletion {
  id: string;
  object: 'text_completion';
  created: number;
  model: string;
  choices: (ChoiceMetadata & { text: string; logprobs?: TextLogprobs | null })[];
  usage?: Usage | null;
}
export interface ResponsesRequest extends RequestOptions {
  input: string | readonly JsonObject[];
  instructions?: string;
  stream?: boolean;
  max_output_tokens?: number;
  temperature?: number;
  top_p?: number;
  previous_response_id?: string;
  store?: boolean;
  text?: JsonObject;
  tools?: readonly JsonObject[];
  tool_choice?: string | JsonObject;
  reasoning?: JsonObject;
  metadata?: Record<string, string>;
}
export interface ModelResponse extends JsonObject {
  id: string;
  object: 'response';
  model: string;
  output: JsonObject[];
  status: string;
  usage?: { input_tokens: number; output_tokens: number; total_tokens: number } | null;
}
export interface ResponseEvent extends JsonObject {
  type: string;
  delta?: string;
  response?: ModelResponse;
}
export interface ModerationRequest extends RequestOptions {
  input: string | readonly string[] | readonly ContentPart[];
}
export interface ModerationResponse {
  id: string;
  model: string;
  results: {
    flagged: boolean;
    categories: Record<string, boolean>;
    category_scores: Record<string, number>;
  }[];
}
export interface ImageRequest extends RequestOptions {
  prompt: string;
  n?: number;
  quality?: string;
  size?: string;
  response_format?: 'url' | 'b64_json';
  style?: string;
  background?: string;
  output_format?: string;
}
export interface ImageResponse {
  created: number;
  data: { url?: string; b64_json?: string; revised_prompt?: string }[];
  usage?: JsonObject;
}
export interface RerankRequest extends RequestOptions {
  query: string;
  documents: readonly string[];
  top_n?: number;
  return_documents?: boolean;
}
export interface RerankResponse {
  id?: string;
  results: { index: number; relevance_score: number; document?: { text: string } }[];
  usage?: JsonObject;
}

export type ModelRequest =
  | CompletionRequest
  | EmbeddingRequest
  | TextCompletionRequest
  | ResponsesRequest
  | ModerationRequest
  | ImageRequest
  | RerankRequest;
export type ModelResult =
  | Completion
  | CompletionChunk
  | EmbeddingResponse
  | TextCompletion
  | ModelResponse
  | ResponseEvent
  | ModerationResponse
  | ImageResponse
  | RerankResponse;
export type StreamResult<R extends { stream?: boolean }, Full, Part> = R extends { stream: true }
  ? AsyncGenerator<Part, void, unknown>
  : 'stream' extends keyof R
    ? true extends R['stream']
      ? Full | AsyncGenerator<Part, void, unknown>
      : Full
    : Full;
export type VectorResult<R extends EmbeddingRequest> = R extends { encoding_format: 'base64' }
  ? string
  : 'encoding_format' extends keyof R
    ? 'base64' extends R['encoding_format']
      ? string | number[]
      : number[]
    : number[];
