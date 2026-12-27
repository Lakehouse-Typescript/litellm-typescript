import { ModelClient } from './client.js';
import {
  BadRequestError,
  check,
  ContextWindowExceededError,
  isObject,
  LiteLLMError,
  NotFoundError,
  RateLimitError,
  ServiceUnavailableError,
} from './errors.js';
import { attempt, backoff, getLLMProvider } from './transport.js';
import { nonempty, streaming, validateRequest } from './validation.js';
import { costPerToken, getUsage, UsageWindow, validatePricing, type Pricing } from './usage.js';
import { cacheKey, ResponseCache } from './cache.js';
import type { CompletionRequest, ModelRequest, ModelResult, Operation, Usage } from './types.js';

export type RoutingStrategy =
  | 'round-robin'
  | 'simple-shuffle'
  | 'least-busy'
  | 'latency-based-routing'
  | 'usage-based-routing'
  | 'cost-based-routing';
export interface Deployment {
  model_name: string;
  litellm_params: Omit<CompletionRequest, 'messages' | 'stream' | 'signal' | 'stream_options'> & {
    rpm?: number;
    tpm?: number;
    max_parallel_requests?: number;
    weight?: number;
  };
  model_info?: { id?: string } & Partial<Pricing>;
  rpm?: number;
  tpm?: number;
}
export type Fallbacks = Record<string, readonly string[]> | readonly Record<string, readonly string[]>[];
export interface RouterSettings {
  routing_strategy?: RoutingStrategy;
  num_retries?: number;
  timeout?: number;
  allowed_fails?: number;
  cooldown_time?: number;
  fallbacks?: Fallbacks;
  context_window_fallbacks?: Fallbacks;
  cache_responses?: boolean;
  cache_ttl?: number;
  cache_max_entries?: number;
}
export interface RouterOptions extends RouterSettings {
  model_list: readonly Deployment[];
  fetch?: typeof globalThis.fetch;
  onEvent?: (event: RoutingEvent) => void | Promise<void>;
}
export interface RoutingEvent {
  operation: Operation;
  model: string;
  group: string;
  deployment?: string;
  outcome: 'success' | 'failure' | 'cancelled' | 'cache_hit';
  duration_ms: number;
  delivered?: boolean;
  usage?: Usage;
  cost?: number;
  code?: string;
}
export interface RouteContext {
  cacheScope?: string;
  allowModel?: (model: string) => boolean;
  onEvent?: (event: RoutingEvent) => void;
}

function positive(n: unknown): n is number {
  return typeof n === 'number' && Number.isFinite(n) && n > 0;
}
function integer(n: unknown): n is number {
  return positive(n) && Number.isSafeInteger(n);
}
function parseFallbacks(value: Fallbacks | undefined, groups: Map<string, Pool>) {
  const result = new Map<string, string[]>();
  for (const entry of Array.isArray(value) ? value : [value ?? {}]) {
    check(isObject(entry), 'Each fallback entry must map names to model lists.');
    for (const [from, names] of Object.entries(entry)) {
      check(from === '*' || groups.has(from), 'Unknown fallback source ' + from + '.');
      check(
        Array.isArray(names) && names.every((n) => nonempty(n) && groups.has(n)),
        'Invalid fallback targets for ' + from + '.',
      );
      result.set(from, [...(result.get(from) ?? []), ...names]);
    }
  }
  return result;
}

class Target {
  readonly window = new UsageWindow();
  readonly pricing?: Pricing;
  readonly params;
  readonly rpm;
  readonly tpm;
  readonly weight;
  readonly parallel;
  active = 0;
  successes = 0;
  failures = 0;
  cancelled = 0;
  consecutive = 0;
  cooldown = 0;
  latency = 0;
  tokens = 0;
  cost = 0;
  constructor(
    readonly id: string,
    deployment: Deployment,
  ) {
    const { rpm, tpm, weight, max_parallel_requests, ...params } = deployment.litellm_params;
    this.params = params;
    this.rpm = rpm ?? deployment.rpm;
    this.tpm = tpm ?? deployment.tpm;
    this.weight = weight ?? 1;
    this.parallel = max_parallel_requests;
    getLLMProvider(params.model, params.custom_llm_provider);
    for (const n of [this.rpm, this.tpm, this.parallel])
      check(n === undefined || integer(n), 'Deployment limits must be positive integers.');
    check(positive(this.weight), 'Deployment weight must be positive.');
    if (params.timeout !== undefined)
      check(positive(params.timeout) && params.timeout <= 2147483, 'Invalid deployment timeout.');
    if (params.num_retries !== undefined)
      check(
        Number.isSafeInteger(params.num_retries) && params.num_retries >= 0,
        'Invalid deployment retry count.',
      );
    const info = deployment.model_info;
    if (info && (info.input_cost_per_token !== undefined || info.output_cost_per_token !== undefined)) {
      validatePricing(info as Pricing);
      this.pricing = info as Pricing;
    }
  }
  available() {
    return (
      this.cooldown <= Date.now() &&
      this.active < (this.parallel ?? Infinity) &&
      !this.window.blocked(this.rpm, this.tpm)
    );
  }
  metric(strategy: RoutingStrategy) {
    switch (strategy) {
      case 'least-busy':
        return this.active;
      case 'usage-based-routing':
        return this.window.used / (this.tpm ?? 1);
      case 'latency-based-routing':
        return this.latency;
      case 'cost-based-routing':
        return this.pricing
          ? this.pricing.input_cost_per_token + this.pricing.output_cost_per_token
          : Infinity;
      default:
        return 0;
    }
  }
}
class Pool {
  readonly targets: Target[] = [];
  private cursor = 0;
  choose(strategy: RoutingStrategy, tried: Set<Target>) {
    const ordered = [...this.targets.slice(this.cursor), ...this.targets.slice(0, this.cursor)];
    const available = ordered.filter((t) => t.available());
    if (!available.length) return;
    const fresh = available.filter((t) => !tried.has(t));
    const options = fresh.length ? fresh : available;
    let selected = options[0]!;
    if (strategy === 'simple-shuffle') {
      let draw = Math.random() * options.reduce((n, t) => n + t.weight, 0);
      for (const t of options)
        if ((draw -= t.weight) < 0) {
          selected = t;
          break;
        }
    } else {
      for (const t of options) if (t.metric(strategy) < selected.metric(strategy)) selected = t;
    }
    this.cursor = (this.targets.indexOf(selected) + 1) % this.targets.length;
    return selected;
  }
  unavailable() {
    const waiting = Math.min(...this.targets.map((t) => t.cooldown - Date.now()));
    return waiting > 0
      ? new ServiceUnavailableError('All deployments are cooling down.', waiting)
      : new RateLimitError('Deployment capacity reached.');
  }
}

function hideUsage(item: ModelResult): ModelResult | undefined {
  if (!('choices' in item) || !Array.isArray(item.choices) || !('usage' in item) || !item.usage)
    return item;
  if (!item.choices.length) return;
  const copy = { ...item };
  if ('usage' in copy) delete copy.usage;
  return copy;
}

export class Router extends ModelClient {
  private readonly groups = new Map<string, Pool>();
  private readonly fallbacks;
  private readonly contextFallbacks;
  private readonly strategy;
  private readonly cache?: ResponseCache;
  constructor(private readonly options: RouterOptions) {
    super();
    check(
      Array.isArray(options.model_list) && options.model_list.length,
      'Configure at least one model in model_list.',
    );
    this.strategy = options.routing_strategy ?? 'round-robin';
    check(
      [
        'round-robin',
        'simple-shuffle',
        'least-busy',
        'latency-based-routing',
        'usage-based-routing',
        'cost-based-routing',
      ].includes(this.strategy),
      'Unknown routing_strategy.',
    );
    for (const n of [options.num_retries, options.allowed_fails])
      check(
        n === undefined || (Number.isSafeInteger(n) && n >= 0),
        'Retry and failure counts must be nonnegative integers.',
      );
    if (options.cooldown_time !== undefined)
      check(options.cooldown_time === 0 || positive(options.cooldown_time), 'Invalid cooldown_time.');
    if (options.timeout !== undefined)
      check(positive(options.timeout) && options.timeout <= 2147483, 'Invalid router timeout.');
    const ids = new Set<string>();
    for (const [i, entry] of options.model_list.entries()) {
      check(
        entry && nonempty(entry.model_name) && isObject(entry.litellm_params),
        'Each model needs model_name and litellm_params.',
      );
      const name = entry.model_name;
      const pool = this.groups.get(name) ?? new Pool();
      const id = entry.model_info?.id ?? name + '-' + i;
      check(nonempty(id) && !ids.has(id), 'Deployment IDs must be unique.');
      ids.add(id);
      pool.targets.push(new Target(id, entry));
      this.groups.set(name, pool);
    }
    this.fallbacks = parseFallbacks(options.fallbacks, this.groups);
    this.contextFallbacks = parseFallbacks(options.context_window_fallbacks, this.groups);
    if (options.cache_responses) {
      const size = options.cache_max_entries ?? 256,
        ttl = options.cache_ttl ?? 60;
      check(integer(size) && positive(ttl), 'Use positive cache_max_entries and cache_ttl.');
      this.cache = new ResponseCache(size, ttl);
    }
  }
  getModelList() {
    return [...this.groups.keys()];
  }
  clearCache() {
    this.cache?.clear();
  }
  hasPricing(name: string) {
    return this.groups.get(name)?.targets.every((t) => !!t.pricing) ?? false;
  }
  stats() {
    return [...this.groups].flatMap(([model_name, pool]) =>
      pool.targets.map((t) => ({
        model_name,
        id: t.id,
        active: t.active,
        successes: t.successes,
        failures: t.failures,
        cancelled: t.cancelled,
        cooldown_ms: Math.max(0, t.cooldown - Date.now()),
        latency_ms: t.latency,
        total_tokens: t.tokens,
        cost: t.cost,
      })),
    );
  }
  protected execute(op: Operation, req: ModelRequest) {
    return this.route(op, req);
  }
  async *route(op: Operation, req: ModelRequest, context: RouteContext = {}): AsyncGenerator<ModelResult> {
    validateRequest(op, req);
    req.signal?.throwIfAborted();
    const model = req.model;
    if (!this.groups.has(model) || context.allowModel?.(model) === false) throw new NotFoundError();
    for (const field of [
      'api_key',
      'api_base',
      'api_version',
      'extra_headers',
      'custom_llm_provider',
      'fetch',
    ] as const) {
      if (req[field] !== undefined) throw new BadRequestError('Configure ' + field + ' on the deployment.');
    }
    const emit = (event: RoutingEvent) => {
      context.onEvent?.(event);
      if (this.options.onEvent) {
        try {
          Promise.resolve(this.options.onEvent(structuredClone(event))).catch(() => {});
        } catch {
          /* Telemetry is best effort. */
        }
      }
    };
    const cacheId =
      this.cache && !streaming(req) && ['chat', 'text', 'embedding', 'rerank'].includes(op)
        ? cacheKey(op, req, context.cacheScope ?? '')
        : undefined;
    if (cacheId) {
      const hit = this.cache?.get(cacheId);
      if (hit) {
        emit({ operation: op, model, group: model, outcome: 'cache_hit', cost: 0, duration_ms: 0 });
        yield hit;
        return;
      }
    }

    const pending = [model],
      seen = new Set<string>();
    let last: LiteLLMError | undefined;
    while (pending.length) {
      const group = pending.shift()!;
      if (seen.has(group) || context.allowModel?.(group) === false) continue;
      seen.add(group);
      const pool = this.groups.get(group)!;
      const tried = new Set<Target>();
      let retries = req.num_retries ?? this.options.num_retries;
      for (let i = 0; ; i++) {
        req.signal?.throwIfAborted();
        const target = pool.choose(this.strategy, tried);
        if (!target) {
          last = i > 0 && last ? last : pool.unavailable();
          break;
        }
        retries ??= target.params.num_retries ?? 0;
        if (i && last && tried.has(target) && !(await backoff(last, i - 1, req.signal))) break;
        if (!target.available()) {
          last = pool.unavailable();
          break;
        }
        tried.add(target);
        const actual = {
          timeout: this.options.timeout,
          fetch: this.options.fetch,
          ...target.params,
          ...req,
          model: target.params.model,
        };
        const meter = streaming(req) && (op === 'chat' || op === 'text');
        const include = 'stream_options' in req && req.stream_options?.include_usage;
        if (meter)
          Object.assign(actual, {
            stream_options: { ...('stream_options' in req && req.stream_options), include_usage: true },
          });
        validateRequest(op, actual);
        target.active++;
        target.window.begin();
        const started = performance.now();
        let delivered = false,
          result: ModelResult | undefined,
          usage: Usage | undefined;
        let outcome: RoutingEvent['outcome'] = 'cancelled',
          code: string | undefined;
        try {
          for await (const item of attempt(op, actual)) {
            usage = getUsage(item) ?? usage;
            const visible = meter && !include ? hideUsage(item) : item;
            if (!visible) continue;
            delivered = true;
            if (!streaming(req)) result = visible;
            else yield visible;
          }
          outcome = 'success';
          target.successes++;
          target.consecutive = 0;
          target.cooldown = 0;
          const elapsed = performance.now() - started;
          target.latency = target.latency ? 0.8 * target.latency + 0.2 * elapsed : elapsed;
        } catch (error) {
          if (req.signal?.aborted) throw error;
          outcome = 'failure';
          target.failures++;
          if (!(error instanceof LiteLLMError)) throw error;
          code = error.code;
          if (error.retryable && ++target.consecutive > (this.options.allowed_fails ?? 2)) {
            target.cooldown = Date.now() + (this.options.cooldown_time ?? 60) * 1000;
            target.consecutive = 0;
          }
          if (delivered || (!error.retryable && !(error instanceof ContextWindowExceededError)))
            throw error;
          last = error;
          if (!error.retryable || i >= retries) break;
          continue;
        } finally {
          target.active--;
          if (outcome === 'cancelled') target.cancelled++;
          const cost = usage && target.pricing ? costPerToken(usage, target.pricing).total : undefined;
          target.cost += cost ?? 0;
          target.tokens += usage?.total_tokens ?? 0;
          target.window.add(usage?.total_tokens ?? 0);
          emit({
            operation: op,
            model,
            group,
            deployment: target.id,
            outcome,
            delivered,
            usage,
            cost,
            code,
            duration_ms: performance.now() - started,
          });
        }
        if (result) {
          if (cacheId) this.cache?.set(cacheId, result);
          yield result;
        }
        return;
      }
      const table = last instanceof ContextWindowExceededError ? this.contextFallbacks : this.fallbacks;
      pending.push(...(table.get(group) ?? table.get('*') ?? []));
    }
    throw last ?? new NotFoundError();
  }
}
