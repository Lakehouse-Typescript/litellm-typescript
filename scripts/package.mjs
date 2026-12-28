import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtemp, readFile, writeFile, copyFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const root = await mkdtemp(join(tmpdir(), 'litellm-package-'));
const run = (command, args, cwd = root) =>
  execFileSync(command, args, {
    cwd,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'inherit'],
    env: { ...process.env, LITELLM_MASTER_KEY: 'example-local-key' },
  });
try {
  const [packed] = JSON.parse(
    run('npm', ['pack', '--silent', '--json', '--pack-destination', root], process.cwd()),
  );
  for (const file of packed.files)
    assert.match(
      file.path,
      /^(dist\/.+\.(js|d\.ts)|README\.md|FEATURES\.md|GUIDE\.md|LICENSE|package\.json|examples\/.+\.(mjs|yaml))$/,
    );
  await writeFile(join(root, 'package.json'), JSON.stringify({ type: 'module', private: true }));
  run('npm', [
    'install',
    '--no-audit',
    '--no-fund',
    '--ignore-scripts',
    join(root, packed.filename),
    '@types/node@>=22',
  ]);
  const installed = join(root, 'node_modules', packed.name);
  for (const name of ['LICENSE', 'FEATURES.md', 'GUIDE.md', 'README.md'])
    assert.ok((await readFile(join(installed, name))).length);
  const bin = join(root, 'node_modules', '.bin', 'litellm-ts');
  assert.equal(run(bin, ['--version']).trim(), packed.version);
  assert.match(run(bin, ['check', '--config', join(installed, 'examples/gateway.yaml')]), /chat, search/);
  for (const [name, output] of [
    ['router', 'primary failure\nbackup success\nParis\ntravel cache_hit'],
    ['gateway', '0 9, 2\n1 10, 2'],
  ]) {
    assert.equal(run(process.execPath, [join(installed, 'examples', name + '.mjs')]).trim(), output);
  }
  await writeFile(
    join(root, 'smoke.mjs'),
    `import {Router, completion} from 'litellm-typescript';
    import {startProxy} from 'litellm-typescript/proxy';
    import assert from 'node:assert/strict';
    for (const value of [Router,completion,startProxy]) assert.equal(typeof value,'function');`,
  );
  run(process.execPath, ['smoke.mjs']);
  await copyFile('test/types.ts', join(root, 'types.ts'));
  let count = 0;
  for (const name of ['README.md', 'FEATURES.md']) {
    const doc = await readFile(join(installed, name), 'utf8');
    for (const [, code] of doc.matchAll(/^```ts\n([\s\S]*?)^```/gm)) {
      await writeFile(join(root, 'snippet-' + count++ + '.ts'), code);
    }
  }
  assert.ok(count > 0);
  await writeFile(
    join(root, 'tsconfig.json'),
    JSON.stringify({
      compilerOptions: {
        module: 'NodeNext',
        target: 'ES2023',
        types: ['node'],
        strict: true,
        noEmit: true,
        skipLibCheck: false,
      },
    }),
  );
  run(resolve('node_modules/.bin/tsc'), ['-p', 'tsconfig.json']);
  console.log(
    `Installed ${packed.filename} (${packed.size} bytes), checked both imports, CLI, offline examples, consumer types and ${count} documentation snippets.`,
  );
} catch (err) {
  if (err.stdout) console.error(err.stdout);
  throw err;
} finally {
  await rm(root, { recursive: true, force: true });
}
