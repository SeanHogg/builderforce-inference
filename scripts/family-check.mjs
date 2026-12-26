#!/usr/bin/env node
/**
 * A family is listed for `BfiEngine`'s CPU backend (crates/bfi-models/src/streamed.rs) once a
 * real file of it answers there as the native engine does: the text of 32 greedy tokens of one
 * chat, from `bfi serve`, which loads files its own way, against the Node addon and the wasm
 * artifact in Chrome. A short answer is compared too, and must end where the family's turn does.
 * That the native engine answers as llama.cpp does, on the same files, is bench/arch-parity.mjs:
 * a family needs both.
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
const MAX_TOKENS = 32;
/** The first answer is longer than MAX_TOKENS. The second must end by itself `within` so many. */
const QUESTIONS = [
  { prompt: 'Name three animals that live in the sea and say one thing about each.' },
  { prompt: 'What is the capital of France? Answer with one word.', within: 10 },
];
/** An engine that misses a turn's end goes on after it: past the bound, or with its marker as text. */
const END_MARKER = /<\|\w+\|>|<end_of_turn>|<\/s>/;
/** Qwen3 thinks first, for longer than MAX_TOKENS, unless told not to. */
const SHORTER = { qwen3: ' /no_think' };
/** Files without a chat template: nothing tells such a model that its turn is over. */
const NO_TEMPLATE = ['llama-mistral'];
/** Over the limit bench/probe-web.mjs sets itself. */
const PROBE_LIMIT_MS = 900_000;

/** `bfi serve`'s answer, `{ text, tokens }`, the request being the one of bench/probe-engine.mjs. */
async function native(file, env, prompt) {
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
    const messages = [{ role: 'user', content: prompt }];
    const request = { model: models.data[0].id, stream: false, max_tokens: MAX_TOKENS, temperature: 0, messages };
    const { choices, usage } = await postJson(Number(values.port), '/v1/chat/completions', request);
    console.log(`bfi serve: ${JSON.stringify(usage)}`);
    const text = choices[0].message.content || choices[0].message.reasoning_content || '';
    // Its finish_reason is "stop" at the limit too: the tokens tell.
    return { text, tokens: usage.completion_tokens };
  };
  try {
    return await Promise.race([ask(), early]);
  } finally {
    server.kill();
    await ended;
  }
}

/** The answer of bench/probe-<kind>.mjs, `{ text, tokens, finish }`. */
async function probe(kind, file, prompt) {
  const script = fileURLToPath(new URL(`../bench/probe-${kind}.mjs`, import.meta.url));
  const { code, out, err } = await spawnCapture(process.execPath, [script, resolve(values[kind]), file, prompt], process.env, PROBE_LIMIT_MS);
  if (code !== 0) throw new Error(`probe-${kind} exited ${code}: ${err}`);
  const [, finish, tokens] = err.match(/^ended: (\w+) after (\d+) tokens$/m);
  return { text: out.replace(/\n$/, ''), tokens: Number(tokens), finish };
}

/**
 * Each build against the native kernels that do its arithmetic. The AVX2 and NEON ones round
 * activations to 8 bits; the wasm ones do not, like the scalar ones. The two ways may choose
 * differently between near-equal tokens (phi3 here: ":" or " -", 0.04 apart in logits).
 */
const KERNELS = { node: {}, web: { BFI_SIMD: 'scalar' } };

/** One question to one build: the line to print. */
async function compare(model, file, kind, { prompt, within }) {
  const asked = within ? prompt + (SHORTER[model.name] ?? '') : prompt;
  try {
    const want = await native(file, KERNELS[kind], asked);
    const got = await probe(kind, file, asked);
    const ended = got.finish === 'stop' && got.tokens <= within && !END_MARKER.test(got.text);
    const same = want.text !== '' && got.text === want.text && got.tokens === want.tokens && (!within || ended);
    return `${same ? 'ok  ' : 'FAIL'} ${kind}: ${JSON.stringify(got)}${same ? '' : `, native ${JSON.stringify(want)}`}`;
  } catch (e) {
    return `FAIL ${kind}: ${e.message}`;
  }
}

let asked = 0;
let failed = 0;
for (const model of pickModels(positionals)) {
  // Alone in its folder, which `bfi serve` takes as its store.
  const dir = resolve(values.dir, model.name);
  mkdirSync(dir, { recursive: true });
  const file = await fetchModel(model, dir);
  console.log(`\n== ${model.name} (${model.file})`);
  for (const question of QUESTIONS.filter((q) => !q.within || !NO_TEMPLATE.includes(model.name))) {
    for (const kind of Object.keys(KERNELS)) {
      const result = await compare(model, file, kind, question);
      console.log(result);
      asked += 1;
      failed += result.startsWith('ok') ? 0 : 1;
    }
  }
}
console.log(`\n${failed} of ${asked} comparisons failed`);
process.exitCode = failed ? 1 : 0;
