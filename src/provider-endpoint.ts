import { AuthenticationError, BadRequestError, check } from './errors.js';
import { nonempty } from './validation.js';
import type { RequestOptions } from './types.js';

export const endpoints = {
  openai: 'https://api.openai.com/v1',
  anthropic: 'https://api.anthropic.com',
  gemini: 'https://generativelanguage.googleapis.com/v1beta',
  ollama: 'http://127.0.0.1:11434',
  hosted_vllm: 'http://127.0.0.1:8000/v1',
  litellm_proxy: 'http://127.0.0.1:4000/v1',
  azure: '',
  groq: 'https://api.groq.com/openai/v1',
  deepseek: 'https://api.deepseek.com',
  openrouter: 'https://openrouter.ai/api/v1',
  mistral: 'https://api.mistral.ai/v1',
  xai: 'https://api.x.ai/v1',
};

export type Provider = keyof typeof endpoints;

export function getLLMProvider(
  model: string,
  custom_llm_provider?: string,
): { provider: Provider; model: string } {
  check(nonempty(model), 'A model name is required.');
  const slash = model.indexOf('/');
  const prefix = slash === -1 ? undefined : model.slice(0, slash);
  const name =
    custom_llm_provider ??
    prefix ??
    (model.startsWith('claude-') ? 'anthropic' : model.startsWith('gemini-') ? 'gemini' : 'openai');
  const provider = name === 'ollama_chat' ? 'ollama' : name === 'vllm' ? 'hosted_vllm' : name;
  check(
    Object.hasOwn(endpoints, provider),
    'Unknown provider. Choose a supported prefix or specify custom_llm_provider.',
  );
  const id = prefix === name ? model.slice(slash + 1) : model;
  check(nonempty(id) && id !== '.' && id !== '..', 'Expected a model after the provider prefix.');
  return { provider: provider as Provider, model: id };
}

export function endpoint(provider: Provider, req: RequestOptions) {
  const keyPrefix = provider === 'litellm_proxy' ? 'LITELLM' : provider.toUpperCase();
  const baseEnv =
    process.env[keyPrefix + '_API_BASE'] ??
    (provider === 'openai' ? process.env.OPENAI_BASE_URL : undefined);
  const base = req.api_base ?? baseEnv ?? endpoints[provider];
  check(nonempty(base), 'Set api_base for ' + provider + '.');
  let url: URL;
  try {
    url = new URL(base);
  } catch {
    throw new BadRequestError('Invalid api_base.');
  }
  check(
    ['http:', 'https:'].includes(url.protocol) &&
      !url.username &&
      !url.password &&
      !url.search &&
      !url.hash,
    'Use an HTTP(S) API root without credentials, query or fragment.',
  );
  const configured = req.api_base == null || base === baseEnv || base === endpoints[provider];
  const apiKey =
    req.api_key ??
    (configured
      ? (process.env[keyPrefix + '_API_KEY'] ??
        (provider === 'gemini' ? process.env.GOOGLE_API_KEY : undefined))
      : undefined);
  if (
    !apiKey &&
    base === endpoints[provider] &&
    !['ollama', 'hosted_vllm', 'litellm_proxy'].includes(provider) &&
    !req.extra_headers
  )
    throw new AuthenticationError('Set ' + keyPrefix + '_API_KEY or pass api_key.');
  let root = url.href.replace(/\/+$/, '');
  if (provider === 'anthropic') root = root.replace(/\/v1$/, '');
  if (provider === 'ollama') root = root.replace(/\/api$/, '');
  if (provider === 'hosted_vllm' && url.pathname === '/') root += '/v1';
  return { root, apiKey };
}
