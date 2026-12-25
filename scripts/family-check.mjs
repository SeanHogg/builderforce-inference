#!/usr/bin/env node
/**
 * A family is listed for `BfiEngine`'s CPU backend (crates/bfi-models/src/streamed.rs) once a
 * real file of it answers there as the native engine does: the text of 32 greedy tokens of one
 * chat, from `bfi serve`, which loads files its own way, against the Node addon and the wasm
 * artifact in Chrome. That the native engine answers as llama.cpp does, on the same files, is
 * bench/arch-parity.mjs: a family needs both.
 *
 *   node scripts/family-check.mjs --bfi <bfi> --node <package dir> --web <dir of bfi_web.js>
 *     --dir <models> <name in bench/models.mjs>...
 */
import { spawn } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

import { spawnCapture } from '../bench/engines-bench.mjs';
import { postJson } from '../bench/local-server.mjs';
import { fetchModel, pickModels } from '../bench/models.mjs';

const text = { type: 'string' };
const { values, positionals } = parseArgs({
  options: { bfi: text, node: text, web: text, dir: text, port: { type: 'string', default: '18434' } },
  allowPositionals: true,
});
const PROMPT = 'Name three animals that live in the sea and say one thing about each.';
/** Over the limit bench/probe-web.mjs sets itself. */
const PROBE_LIMIT_MS = 900_000;

/** `bfi serve`'s answer, the request being the one of bench/probe-engine.mjs. */
async function native(file, env) {
  const args = ['serve', '--port', values.port, '--models-dir', dirname(file)];
  const server = spawn(resolve(values.bfi), args, { stdio: 'inherit', env: { ...process.env, ...env } });
  const ended = new Promise((settle) => server.once('close', settle));
  const early = ended.then((code) => {
    throw new Error(`bfi serve ended (${code})`);
  });
  const ask = async () => {
    let models;
    for (let tries = 0; !models; tries++) {
      models = await fetch(`http://127.0.0.1:${values.port}/v1/models`).then((r) => r.json(), (e) => {
        if (tries === 60) throw e;
        return new Promise((next) => setTimeout(next, 500));
      });
    }
    const messages = [{ role: 'user', content: PROMPT }];
    const request = { model: models.data[0].id, stream: false, max_tokens: 32, temperature: 0, messages };
    const { choices, usage } = await postJson(Number(values.port), '/v1/chat/completions', request);
    console.log(`bfi serve: ${JSON.stringify(usage)}`);
    return choices[0].message.content || choices[0].message.reasoning_content || '';
  };
  try {
    return await Promise.race([ask(), early]);
  } finally {
    server.kill();
    await ended;
  }
}

/** The answer of bench/probe-<kind>.mjs. */
async function probe(kind, file) {
  const script = fileURLToPath(new URL(`../bench/probe-${kind}.mjs`, import.meta.url));
  const { code, out, err } = await spawnCapture(process.execPath, [script, resolve(values[kind]), file, PROMPT], process.env, PROBE_LIMIT_MS);
  if (code !== 0) throw new Error(`probe-${kind} exited ${code}: ${err}`);
  return out.replace(/\n$/, '');
}

/**
 * Each build against the native kernels that do its arithmetic. The AVX2 and NEON ones round
 * activations to 8 bits; the wasm ones do not, like the scalar ones. The two ways may choose
 * differently between near-equal tokens (phi3 here: ":" or " -", 0.04 apart in logits).
 */
const KERNELS = { node: {}, web: { BFI_SIMD: 'scalar' } };

let failed = 0;
for (const model of pickModels(positionals)) {
  // Alone in its folder, which `bfi serve` takes as its store.
  const dir = resolve(values.dir, model.name);
  mkdirSync(dir, { recursive: true });
  const file = await fetchModel(model, dir);
  console.log(`\n== ${model.name} (${model.file})`);
  for (const [kind, env] of Object.entries(KERNELS)) {
    let result;
    try {
      const want = await native(file, env);
      const got = await probe(kind, file);
      result = want !== '' && got === want ? `ok   ${kind}: ${JSON.stringify(want)}` : `FAIL ${kind}: ${JSON.stringify(got)}, native ${JSON.stringify(want)}`;
    } catch (e) {
      result = `FAIL ${kind}: ${e.message}`;
    }
    console.log(result);
    failed += result.startsWith('ok') ? 0 : 1;
  }
}
console.log(`\n${failed} of ${positionals.length * 2} comparisons failed`);
process.exitCode = failed ? 1 : 0;
