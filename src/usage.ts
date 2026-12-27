import { check, isObject } from './errors.js';
import { count, isCount, usage } from './providers/common.js';
import type { ModelResult, Usage } from './types.js';

export interface Pricing {
  input_cost_per_token: number;
  output_cost_per_token: number;
  cache_read_input_token_cost?: number;
  cache_creation_input_token_cost?: number;
}
export function validatePricing(pricing: Pricing) {
  for (const k of [
    'input_cost_per_token',
    'output_cost_per_token',
    'cache_read_input_token_cost',
    'cache_creation_input_token_cost',
  ] as const) {
    const value = pricing[k];
    if (value === undefined && k.startsWith('cache_')) continue;
    check(
      typeof value === 'number' && Number.isFinite(value) && value >= 0,
      k + ' must be a nonnegative cost per token.',
    );
  }
}
export function costPerToken(tokens: Pick<Usage, 'prompt_tokens'> & Partial<Usage>, pricing: Pricing) {
  validatePricing(pricing);
  const { prompt_tokens, completion_tokens = 0, prompt_tokens_details: details } = tokens;
  const read = details?.cached_tokens ?? 0,
    write = details?.cache_creation_tokens ?? 0;
  check(
    [prompt_tokens, completion_tokens, read, write].every((v) => Number.isSafeInteger(v) && v >= 0) &&
      read + write <= prompt_tokens,
    'Invalid usage for pricing.',
  );
  const regular = pricing.input_cost_per_token;
  const input =
    (prompt_tokens - read - write) * regular +
    read * (pricing.cache_read_input_token_cost ?? regular) +
    write * (pricing.cache_creation_input_token_cost ?? regular);
  const output = completion_tokens * pricing.output_cost_per_token;
  return { input, output, total: input + output };
}
export function getUsage(value: ModelResult): Usage | undefined {
  const response = 'response' in value && isObject(value.response) ? value.response : value;
  if (!('usage' in response) || !isObject(response.usage)) return;
  const u = response.usage;
  const input = u.prompt_tokens ?? u.input_tokens;
  const output = u.completion_tokens ?? u.output_tokens ?? 0;
  if (!isCount(input) || !isCount(output)) return;
  const result = usage(input, output);
  result.total_tokens = count(u.total_tokens) || result.total_tokens;
  const d = u.prompt_tokens_details ?? u.input_tokens_details;
  if (isObject(d)) {
    const cached_tokens = Math.min(count(d.cached_tokens), result.prompt_tokens);
    result.prompt_tokens_details = {
      cached_tokens,
      cache_creation_tokens: Math.min(count(d.cache_creation_tokens), result.prompt_tokens - cached_tokens),
    };
  }
  return result;
}
export function completionCost(value: ModelResult, pricing: Pricing): number {
  const tokens = getUsage(value);
  check(tokens, 'A provider usage report is required to calculate cost.');
  return costPerToken(tokens, pricing).total;
}

export class UsageWindow {
  private start = Date.now();
  private requests = 0;
  private tokens = 0;
  private refresh() {
    if (Date.now() >= this.start + 60000) {
      this.requests = this.tokens = 0;
      this.start = Date.now();
    }
  }
  blocked(rpm?: number, tpm?: number) {
    this.refresh();
    return this.requests >= (rpm ?? Infinity) || this.tokens >= (tpm ?? Infinity);
  }
  begin() {
    this.refresh();
    this.requests++;
  }
  add(tokens: number) {
    this.refresh();
    this.tokens += tokens;
  }
  get remainingMs() {
    return Math.max(0, this.start + 60000 - Date.now());
  }
  get used() {
    this.refresh();
    return this.tokens;
  }
}
