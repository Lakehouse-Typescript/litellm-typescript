#!/usr/bin/env node
import { readFile } from 'node:fs/promises';
import { text as readText } from 'node:stream/consumers';
import { validateProxyOptions } from './config.js';
import { parseArgs } from 'node:util';
import { completion, embedding } from './client.js';
import { check, LiteLLMError } from './errors.js';
import { loadConfig, startProxy, type ProxyOptions } from './proxy.js';
import { Router } from './router.js';
import { nonempty } from './validation.js';

const invokedName = process.argv[1]?.split(/[\\/]/).pop();
const cliName = invokedName === 'litellm-typescript' ? invokedName : 'litellm-ts';

const help = `Usage: ${cliName} <command> [options]

  serve --config FILE                      Start a configured gateway
  serve --model PROVIDER/MODEL             Serve a single model
  check --config FILE                      Validate gateway settings
  chat --model PROVIDER/MODEL "prompt"     Stream a chat answer
  embed --model PROVIDER/MODEL "text"      Print embeddings as JSON

  --api-base URL       Override the provider API root
  --alias NAME         Public model name in single-model mode
  --host HOST          Listen address (127.0.0.1)
  --port PORT          Listen port (4000, use 0 for a free port)
  --max-tokens N       Limit generation
  --json               Return a complete chat result as JSON
  --help, -h           Show usage
  --version, -v        Show the installed version

Example:
  ${cliName} check --config ./config.yaml

Set LITELLM_MASTER_KEY for gateway authentication. For a custom API root,
set LITELLM_API_KEY to send an upstream bearer key. Chat and embed read
standard input when the prompt is omitted.`;

async function main() {
  const {
    values,
    positionals: [cmd, ...words],
  } = parseArgs({
    allowPositionals: true,
    options: {
      help: { type: 'boolean', short: 'h' },
      version: { type: 'boolean', short: 'v' },
      config: { type: 'string', short: 'c' },
      model: { type: 'string', short: 'm' },
      alias: { type: 'string' },
      host: { type: 'string' },
      port: { type: 'string' },
      'api-base': { type: 'string' },
      'max-tokens': { type: 'string' },
      json: { type: 'boolean' },
    },
  });
  if (values.version)
    return console.log(
      JSON.parse(await readFile(new URL('../package.json', import.meta.url), 'utf8')).version,
    );
  if (values.help || !cmd) return console.log(help);
  const model = values.model;
  const api_base = values['api-base'];
  const api_key = api_base ? process.env.LITELLM_API_KEY : undefined;
  if (cmd === 'serve' || cmd === 'check') {
    check(!words.length, 'Unexpected arguments.');
    check(
      !values.config || !(model || api_base || values.alias),
      'Choose a configuration file or single-model options.',
    );
    let options: ProxyOptions;
    if (values.config) options = await loadConfig(values.config);
    else {
      check(nonempty(model), 'Supply --config or --model.');
      options = {
        router: new Router({
          model_list: [{ model_name: values.alias ?? model, litellm_params: { model, api_base, api_key } }],
        }),
      };
    }
    options.master_key ??= process.env.LITELLM_MASTER_KEY;
    if (values.port !== undefined) check(/^\d+$/.test(values.port), 'Expected a port number.');
    options.host = values.host;
    options.port = values.port === undefined ? 4000 : Number(values.port);
    if (cmd === 'check') {
      validateProxyOptions(options);
      return console.log('Models: ' + options.router.getModelList().join(', '));
    }
    const gateway = await startProxy(options);
    console.log('Listening on ' + gateway.url);
    for (const signal of ['SIGINT', 'SIGTERM'] as const)
      process.once(signal, () => {
        void gateway.close();
      });
    return;
  }
  check(cmd === 'chat' || cmd === 'embed', 'Expected serve, check, chat or embed. Use --help for usage.');
  check(nonempty(model), 'Supply --model.');
  check(words.length || !process.stdin.isTTY, 'Supply a prompt or pipe text on standard input.');
  const text = words.length ? words.join(' ') : await readText(process.stdin);
  const request = { model, api_base, api_key };
  if (cmd === 'embed') return console.log(JSON.stringify(await embedding({ ...request, input: text })));
  const max_tokens = values['max-tokens'] === undefined ? undefined : Number(values['max-tokens']);
  const query = { ...request, messages: [{ role: 'user' as const, content: text }], max_tokens };
  if (values.json) return console.log(JSON.stringify(await completion(query)));
  for await (const chunk of await completion({ ...query, stream: true })) {
    const part = chunk.choices[0]?.delta.content;
    if (part) process.stdout.write(part);
  }
  process.stdout.write('\n');
}
main().catch((e) => {
  if (e instanceof Error && 'code' in e && e.code === 'ERR_PARSE_ARGS_UNKNOWN_OPTION') {
    const message = e.message.split('. To specify a positional argument')[0];
    console.error(`${cliName}: ${message}\nRun ${cliName} --help for usage.`);
  } else {
    console.error(
      e instanceof LiteLLMError && e.upstream
        ? 'Model provider returned ' + e.status + ' (' + e.code + ').'
        : e.message,
    );
  }
  process.exitCode = 1;
});
