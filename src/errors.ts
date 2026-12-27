import type { JsonObject } from './types.js';

export class LiteLLMError extends Error {
  upstream = false;
  constructor(
    message: string,
    readonly status: number,
    readonly code: string,
    readonly retryAfterMs?: number,
  ) {
    super(message);
    this.name = new.target.name;
  }
  get retryable() {
    return [408, 409, 429].includes(this.status) || this.status >= 500;
  }
  toJSON() {
    return { error: { message: this.message, type: this.name, code: this.code, param: null } };
  }
}
export class BadRequestError extends LiteLLMError {
  constructor(message: string, code = 'invalid_request_error') {
    super(message, 400, code);
  }
}
export class AuthenticationError extends LiteLLMError {
  constructor(message = 'A valid API key is required.') {
    super(message, 401, 'authentication_error');
  }
}
export class PermissionDeniedError extends LiteLLMError {
  constructor(message: string) {
    super(message, 403, 'permission_denied');
  }
}
export class NotFoundError extends LiteLLMError {
  constructor(message = 'Unknown model.') {
    super(message, 404, 'not_found');
  }
}
export class RateLimitError extends LiteLLMError {
  constructor(message = 'Rate limit reached.', retryAfterMs?: number) {
    super(message, 429, 'rate_limit_error', retryAfterMs);
  }
}
export class Timeout extends LiteLLMError {
  constructor() {
    super('Provider request timed out.', 408, 'timeout');
  }
}
export class APIConnectionError extends LiteLLMError {
  constructor(message = 'Could not reach the model provider.') {
    super(message, 502, 'api_connection_error');
  }
}
export class InvalidResponseError extends LiteLLMError {
  constructor(message = 'Unexpected response from the model provider.') {
    super(message, 502, 'invalid_response');
  }
}
export class ContextWindowExceededError extends BadRequestError {
  constructor(message: string) {
    super(message, 'context_length_exceeded');
  }
}
export class ServiceUnavailableError extends LiteLLMError {
  constructor(message: string, retryAfterMs?: number) {
    super(message, 503, 'service_unavailable', retryAfterMs);
  }
}
export function isObject(value: unknown): value is JsonObject {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}
export function check(ok: unknown, message: string): asserts ok {
  if (!ok) throw new BadRequestError(message);
}
export function expectResponse(ok: unknown, message?: string): asserts ok {
  if (!ok) throw new InvalidResponseError(message);
}
export function providerError(status: number, data: unknown, retryAfterMs?: number): LiteLLMError {
  const error = isObject(data) ? (data.error ?? data) : data;
  const detail = isObject(error) ? error.message : error;
  const message =
    typeof detail === 'string' && detail.trim()
      ? detail.slice(0, 1024)
      : 'Provider returned HTTP ' + status + '.';
  const code = isObject(error) ? (error.code ?? error.type) : undefined;
  if (
    code === 'context_length_exceeded' ||
    (status === 400 && /context (length|window)|prompt is too long/i.test(message))
  )
    return new ContextWindowExceededError(message);
  if (status === 400) return new BadRequestError(message);
  if (status === 401) return new AuthenticationError(message);
  if (status === 403) return new PermissionDeniedError(message);
  if (status === 404) return new NotFoundError(message);
  if (status === 408) return new Timeout();
  if (status === 429 || code === 'rate_limit_error') return new RateLimitError(message, retryAfterMs);
  if (status === 503 || code === 'overloaded_error')
    return new ServiceUnavailableError(message, retryAfterMs);
  return new LiteLLMError(message, status, 'api_error', retryAfterMs);
}
