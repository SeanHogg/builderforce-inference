#!/usr/bin/env node
/**
 * A family is listed for `BfiEngine`'s CPU backend once a real file of it answers there as
 * the native engine does: 32 greedy tokens of one chat, from `bfi serve` (which loads files
 * its own way), from the Node addon and from the wasm artifact in Chrome. BfiEngine gives no
 * token ids, so the text and the token counts stand in for them.
 * That the native engine itself answers as llama.cpp does, on the same files, is
 * bench/arch-parity.mjs (arch-parity.yml): a family needs both.
 *
 *   node scripts/family-check.mjs --bfi <bfi> --addon <bfi_node.node> <model.gguf>...
 *
 * Every model must be alone in its folder, which `bfi serve` takes as its store.
 */
import { spawn } from 'node:child_process';
import { createReadStream, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { basename, dirname, resolve } from 'node:path';
import { Readable } from 'node:stream';
import { isDeepStrictEqual, parseArgs } from 'node:util';

import { inChrome, inCrate } from '../crates/bfi-web/in-chrome.mjs';

const { values, positionals } = parseArgs({
  options: { bfi: { type: 'string' }, addon: { type: 'string' }, port: { type: 'string', default: '18434' } },
  allowPositionals: true,
});
const { BfiEngine } = createRequire(import.meta.url)('../crates/bfi-node/index.js').loadBfiNode(resolve(values.addon));

const REQUEST = {
  max_tokens: 32,
  temperature: 0,
  messages: [{ role: 'user', content: 'Name three animals that live in the sea and say one thing about each.' }],
};
const CHROME_MINUTES = 25;

/** What two engines must agree on. Not the finish reason: `bfi serve` says `stop` at the token limit too. */
const answerOf = ({ choices: [{ message }], usage }) => ({
  content: message.content,
  prompt_tokens: usage.prompt_tokens,
  completion_tokens: usage.completion_tokens,
});

async function native(file) {
  const url = `http://127.0.0.1:${values.port}/v1`;
  const server = spawn(values.bfi, ['serve', '--port', values.port, '--models-dir', dirname(file)], { stdio: 'inherit' });
  const ended = new Promise((_, reject) => server.once('exit', (code) => reject(new Error(`bfi serve ended (${code})`))));
  const ask = async () => {
    let models;
    for (let tries = 0; !models; tries++) {
      models = await fetch(`${url}/models`).then((r) => r.json(), (e) => {
        if (tries === 60) throw e;
      });
      if (!models) await new Promise((next) => setTimeout(next, 500));
    }
    const body = JSON.stringify({ ...REQUEST, model: models.data[0].id });
    const response = await fetch(`${url}/chat/completions`, { method: 'POST', headers: { 'content-type': 'application/json' }, body });
    const text = await response.text();
    if (!response.ok) throw new Error(`bfi serve: ${response.status} ${text}`);
    return JSON.parse(text);
  };
  try {
    return await Promise.race([ask(), ended]);
  } finally {
    ended.catch(() => {});
    server.kill();
  }
}

async function node(file) {
  const engine = await BfiEngine.create({ backend: 'cpu' });
  try {
    await engine.load(Readable.toWeb(createReadStream(file)), statSync(file).size);
    return JSON.parse(await engine.chat(JSON.stringify(REQUEST), () => {}));
  } finally {
    engine.dispose();
  }
}

async function chrome(file) {
  const page = `<!doctype html><meta charset="utf-8"><script type="module">
let result;
try {
  const { default: init, BfiEngine } = await import('/pkg/bfi_web.js');
  await init({ module_or_path: '/pkg/bfi_web_bg.wasm' });
  const engine = await BfiEngine.create({ backend: 'cpu' });
  const file = await fetch(${JSON.stringify(`/model/${basename(file)}`)});
  await engine.load(file.body, Number(file.headers.get('content-length')));
  result = JSON.parse(await engine.chat(${JSON.stringify(JSON.stringify(REQUEST))}, () => {}));
} catch (e) {
  result = { error: String(e?.stack ?? e) };
}
await fetch('/result', { method: 'POST', body: JSON.stringify(result) });
</script>`;
  const result = await inChrome({
    pages: { '/': page },
    dirs: { '/pkg/': inCrate('pkg'), '/model/': dirname(file) },
    timeoutMs: CHROME_MINUTES * 60_000,
  });
  if (result.error) throw new Error(result.error);
  return result;
}

let failed = 0;
for (const file of positionals.map((p) => resolve(p))) {
  console.log(`\n== ${basename(file)}`);
  const answers = {};
  for (const [host, run] of Object.entries({ native, node, chrome })) {
    const started = performance.now();
    answers[host] = await run(file).then(answerOf, (e) => ({ error: String(e?.message ?? e) }));
    console.log(`${host} (${((performance.now() - started) / 1000).toFixed(1)} s): ${JSON.stringify(answers[host])}`);
  }
  for (const host of ['node', 'chrome']) {
    const same = !answers.native.error && isDeepStrictEqual(answers[host], answers.native);
    console.log(`${same ? 'ok  ' : 'FAIL'} ${host} against native`);
    failed += same ? 0 : 1;
  }
}
console.log(`\n${failed} of ${positionals.length * 2} comparisons failed`);
process.exitCode = failed || !positionals.length ? 1 : 0;
