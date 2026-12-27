import { readFile } from 'node:fs/promises';
import { parse } from 'yaml';
import { BadRequestError, check, isObject } from './errors.js';
import { Router, type Deployment, type RouterSettings } from './router.js';
import { nonempty } from './validation.js';
import type { ProxyOptions } from './proxy.js';
import type { JsonObject } from './types.js';
import type { VirtualKey } from './keys.js';
import { KeyStore } from './keys.js';

export function validateProxyOptions(options: ProxyOptions) {
  const { router, host = '127.0.0.1', port = 4000, maxBodyBytes = 4 * 1024 ** 2 } = options;
  const keys = new KeyStore(router, options.master_key, options.virtual_keys);
  if (options.database_path !== undefined) {
    check(
      nonempty(options.database_path) && options.database_path !== ':memory:',
      'Set database_path to a local file.',
    );
    check(nonempty(options.master_key), 'Set a master key for persistent key management.');
  }
  check(
    keys.requiresKey || ['127.0.0.1', '::1', 'localhost'].includes(host),
    'Set a master key or virtual keys to listen on a network interface.',
  );
  check(Number.isSafeInteger(port) && port >= 0 && port <= 65535, 'Invalid port.');
  check(Number.isSafeInteger(maxBodyBytes) && maxBodyBytes > 0, 'Invalid maxBodyBytes.');
  return keys;
}

function fields(obj: unknown, valid: string[], label: string): asserts obj is JsonObject {
  check(isObject(obj), 'Expected ' + label + ' to be an object.');
  for (const key of Object.keys(obj))
    check(valid.includes(key), 'Unknown ' + label + ' field ' + key + '.');
}

function expand(value: unknown, env: NodeJS.ProcessEnv, depth = 0): unknown {
  check(depth < 48, 'Configuration nesting is too deep.');
  if (typeof value === 'string' && value.startsWith('os.environ/')) {
    const name = value.slice('os.environ/'.length);
    check(/^[A-Za-z_][A-Za-z0-9_]*$/.test(name), 'Expected an environment variable name.');
    const result = env[name];
    check(nonempty(result), 'Set environment variable ' + name + '.');
    return result;
  }
  if (Array.isArray(value)) return value.map((v) => expand(v, env, depth + 1));
  if (isObject(value))
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, expand(v, env, depth + 1)]));
  return value;
}
export function parseConfig(source: string, env: NodeJS.ProcessEnv = process.env): ProxyOptions {
  let raw: unknown;
  try {
    raw = parse(source, { maxAliasCount: 20, prettyErrors: false });
  } catch {
    throw new BadRequestError('Expected valid YAML or JSON configuration.');
  }
  const config = expand(raw, env);
  fields(
    config,
    ['model_list', 'general_settings', 'router_settings', 'litellm_settings', 'virtual_keys'],
    'configuration',
  );
  check(Array.isArray(config.model_list), 'Expected a model_list array.');
  for (const item of config.model_list) {
    fields(item, ['model_name', 'litellm_params', 'model_info', 'rpm', 'tpm'], 'deployment');
    const params = item.litellm_params;
    fields(
      params,
      [
        'model',
        'api_key',
        'api_base',
        'api_version',
        'custom_llm_provider',
        'extra_headers',
        'timeout',
        'num_retries',
        'extra_body',
        'rpm',
        'tpm',
        'weight',
        'max_parallel_requests',
        'temperature',
        'max_tokens',
        'max_completion_tokens',
        'stop',
        'top_p',
        'seed',
        'n',
        'presence_penalty',
        'frequency_penalty',
        'logit_bias',
        'tools',
        'tool_choice',
        'parallel_tool_calls',
        'response_format',
        'logprobs',
        'top_logprobs',
        'reasoning_effort',
        'store',
        'metadata',
        'user',
      ],
      'litellm_params',
    );
    if (params.api_base !== undefined) {
      check(nonempty(params.api_base) && URL.canParse(params.api_base), 'Expected an HTTP(S) api_base.');
      const url = new URL(params.api_base);
      check(
        ['http:', 'https:'].includes(url.protocol) &&
          !url.username &&
          !url.password &&
          !url.search &&
          !url.hash,
        'Expected an HTTP(S) API root.',
      );
    }
    for (const name of ['api_key', 'custom_llm_provider', 'api_version'])
      check(
        params[name] === undefined || typeof params[name] === 'string',
        'Expected text for ' + name + '.',
      );
    if (params.extra_headers !== undefined)
      check(
        isObject(params.extra_headers) &&
          Object.values(params.extra_headers).every((v) => typeof v === 'string'),
        'Expected string extra_headers.',
      );
    if (params.extra_body !== undefined)
      check(isObject(params.extra_body), 'Expected an extra_body object.');
    if (item.model_info !== undefined)
      fields(
        item.model_info,
        [
          'id',
          'input_cost_per_token',
          'output_cost_per_token',
          'cache_read_input_token_cost',
          'cache_creation_input_token_cost',
        ],
        'model_info',
      );
  }
  const settings = config.router_settings ?? {};
  fields(
    settings,
    [
      'routing_strategy',
      'num_retries',
      'timeout',
      'allowed_fails',
      'cooldown_time',
      'fallbacks',
      'context_window_fallbacks',
      'cache_responses',
      'cache_max_entries',
      'cache_ttl',
    ],
    'router_settings',
  );
  const general = config.general_settings ?? {};
  fields(general, ['master_key', 'max_body_bytes', 'database_path'], 'general_settings');
  const litellm = config.litellm_settings ?? {};
  fields(
    litellm,
    ['cache', 'num_retries', 'request_timeout', 'fallbacks', 'context_window_fallbacks'],
    'litellm_settings',
  );
  const { cache, request_timeout, ...defaults } = litellm;
  const routerSettings = { cache_responses: cache, timeout: request_timeout, ...defaults, ...settings };
  check(
    routerSettings.cache_responses === undefined || typeof routerSettings.cache_responses === 'boolean',
    'Expected a boolean cache setting.',
  );
  check(
    config.virtual_keys === undefined || Array.isArray(config.virtual_keys),
    'Expected a virtual_keys array.',
  );
  const router = new Router({
    ...(routerSettings as RouterSettings),
    model_list: config.model_list as Deployment[],
  });
  const options = {
    router,
    master_key: (general.master_key === undefined ? env.LITELLM_MASTER_KEY : general.master_key) as
      string | undefined,
    virtual_keys: config.virtual_keys as VirtualKey[] | undefined,
    maxBodyBytes: general.max_body_bytes as number | undefined,
    database_path: general.database_path as string | undefined,
  };
  validateProxyOptions(options);
  return options;
}
export async function loadConfig(file: string, env?: NodeJS.ProcessEnv) {
  return parseConfig(await readFile(file, 'utf8'), env);
}
