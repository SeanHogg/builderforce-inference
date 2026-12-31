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
 *     --dir <models> [--quantize <llama-quantize>] [--template-tools <template_tools>]
 *     <name in bench/models.mjs or mamba>...
 *
 * With `--template-tools` (crates/bfi-runtime/examples/template_tools.rs) each model's line about
 * whether its chat template renders offered tools is printed, and added to CI's job summary.
 *
 * With `--quantize` the engines read a copy of each file that llama.cpp wrote, the weights
 * unchanged, and answer as the native one does on the file itself: bfi reads what llama.cpp's
 * writer makes of a header now, which the published files may be older than.
 */
import { execFileSync, spawn } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

import { readHeader } from '../bench/gguf-head.mjs';
import { postJson } from '../bench/local-server.mjs';
import { fetchModel, pickModels } from '../bench/models.mjs';
import { runProbe } from '../bench/run-probe.mjs';

const text = { type: 'string' };
const { values, positionals } = parseArgs({
  options: { bfi: text, node: text, web: text, dir: text, quantize: text, 'template-tools': text, port: { type: 'string', default: '18434' } },
  allowPositionals: true,
});
// A lookup that found no tool must not pass as a check of the files themselves.
if (values.quantize !== undefined && !existsSync(values.quantize)) throw new Error(`--quantize: no file "${values.quantize}"`);
const templateTools = values['template-tools'];
if (templateTools !== undefined && !existsSync(templateTools)) throw new Error(`--template-tools: no file "${templateTools}"`);
/**
 * `limitMs` is what an engine gets for one answer. The slowest to the first two questions, phi3 in
 * Chrome, takes 3.5 minutes, and to THOUGHT, Bonsai 2 4B there, about 12. The job takes about 17
 * of its 45 minutes on main, and half an hour more of its 120 on a branch: either way two
 * questions may hang and the job still ends with its report.
 */
const MINUTE = 60_000;
/** The first answer is cut at `max` tokens. The second must end by itself `within` so many. */
const LONG = { prompt: 'Name three animals that live in the sea and say one thing about each.', max: 32, limitMs: 10 * MINUTE };
const SHORT = { prompt: 'What is the capital of France? Answer with one word.', max: 32, within: 10, limitMs: 10 * MINUTE };
/** An engine that misses a turn's end goes on after it: past the bound, or with its marker as text. */
const END_MARKER = /<\|\w+\|>|<end_of_turn>|<\/s>/;
/** For a model that always thinks first (Bonsai 2: some 100 tokens here): long enough to be the only one. */
const THOUGHT = { ...SHORT, max: 160, within: 140, limitMs: 25 * MINUTE };
// The F16 base checkpoint compared against llama.cpp b13628 in run 52822343856.
const MAMBA = {
  name: 'mamba', repo: 'mradermacher/Mamba-130M-GGUF', file: 'Mamba-130M.f16.gguf',
  rev: '499448714df0a20b054780e9f3f86766810a7df7',
  sha256: '796c4b341055dc9cd9efd8ead79721be26dd288f82ef92c71bba2f145158b602',
};
/** The questions of a model that is not asked those two. */
const QUESTIONS = {
  // It thinks first, for longer than that, unless told not to.
  qwen3: [LONG, { ...SHORT, prompt: `${SHORT.prompt} /no_think` }],
  // The file has no chat template: nothing tells the model that its turn is over.
  'llama-mistral': [LONG],
  // Another base checkpoint. Compare completions including multibyte input.
  mamba: [LONG, { ...LONG, prompt: 'const café = 42; // 東京' }],
  // A merge tuned to write fiction: nothing says that it ends a short answer in time. Its 0.9 GB
  // are whole in Chrome's 4 GiB, which a full-size file of this family is too large for.
  qwen3moe: [LONG],
  'qwen35-bonsai2-2b': [THOUGHT],
  'qwen35-bonsai2-4b': [THOUGHT],
};
/** The probes that did not end by themselves. */
let killed = 0;

/** `bfi serve`'s answer, `{ text, tokens, finish }`, the request being the one of bench/probe-engine.mjs. */
async function native(file, env, { prompt, max, limitMs }) {
  const args = ['serve', '--port', values.port, '--models-dir', dirname(file)];
  const server = spawn(resolve(values.bfi), args, { stdio: 'inherit', env: { ...process.env, ...env } });
  const ended = new Promise((settle) => server.once('close', settle));
  const early = ended.then((code) => {
    throw new Error(`bfi serve ended (${code})`);
  });
  let timer;
  const late = new Promise((_, reject) => {
    timer = setTimeout(() => {
      server.kill('SIGKILL');
      reject(new Error(`bfi serve: no answer after ${limitMs / 1000} s`));
    }, limitMs);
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
    const request = { model: models.data[0].id, stream: false, max_tokens: max, temperature: 0, messages };
    const { choices, usage } = await postJson(Number(values.port), '/v1/chat/completions', request);
    console.log(`bfi serve: ${JSON.stringify(usage)}`);
    const text = choices[0].message.content || choices[0].message.reasoning_content || '';
    return { text, tokens: usage.completion_tokens, finish: choices[0].finish_reason };
  };
  try {
    return await Promise.race([ask(), late, early]);
  } finally {
    clearTimeout(timer);
    server.kill();
    const stuck = setTimeout(() => server.kill('SIGKILL'), 10_000);
    await ended;
    clearTimeout(stuck);
  }
}

/** The answer of bench/probe-<kind>.mjs, `{ text, tokens, finish }`. */
async function probe(kind, file, { prompt, max, limitMs }) {
  const script = fileURLToPath(new URL(`../bench/probe-${kind}.mjs`, import.meta.url));
  const name = `${basename(dirname(file))}, ${kind}`;
  const run = await runProbe(process.execPath, [script, resolve(values[kind]), file, prompt, String(max)], process.env, limitMs, { name });
  killed += run.killed ? 1 : 0;
  if (run.code !== 0) throw new Error(`probe-${kind} exited ${run.code}: ${run.err}`);
  const [, finish, tokens] = run.err.match(/^ended: (\w+) after (\d+) tokens$/m);
  return { text: run.out.replace(/\n$/, ''), tokens: Number(tokens), finish };
}

/**
 * Each build against the native kernels that do its arithmetic. The AVX2 and NEON ones round
 * activations to 8 bits; the wasm ones do not, like the scalar ones. The two ways may choose
 * differently between near-equal tokens (phi3 here: ":" or " -", 0.04 apart in logits).
 */
const KERNELS = { node: {}, web: { BFI_SIMD: 'scalar' } };

/** One question about `file` to one build, and to the native engine about `given`: the line to print. */
async function compare(file, given, kind, question) {
  try {
    const want = await native(given, KERNELS[kind], question);
    const got = await probe(kind, file, question);
    const ended = got.finish === 'stop' && got.tokens <= question.within && !END_MARKER.test(got.text);
    const equal = got.text === want.text && got.tokens === want.tokens && got.finish === want.finish;
    const same = want.text !== '' && equal && (!question.within || ended);
    return `${same ? 'ok  ' : 'FAIL'} ${kind}: ${JSON.stringify(got)}${same ? '' : `, native ${JSON.stringify(want)}`}`;
  } catch (e) {
    return `FAIL ${kind}: ${e.message}`;
  }
}

/** llama.cpp's copy of `given`, alone in its folder. Each tensor has the four dims its writer gives it. */
function copied(given, name) {
  const dir = resolve(`${values.dir}-copied`, name);
  mkdirSync(dir, { recursive: true });
  const file = join(dir, basename(given));
  execFileSync(values.quantize, [given, file, 'COPY'], { stdio: ['ignore', 'ignore', 'inherit'] });
  const ranks = new Set(readHeader(readFileSync(file)).tensors.map((t) => t.dims.length));
  if (ranks.size !== 1 || !ranks.has(4)) throw new Error(`llama-quantize wrote tensors of ${[...ranks]} dims, not 4`);
  return file;
}

/** The native engine's answer about a copy and about the file itself: the line to print. */
async function compareNative(file, given, question) {
  try {
    const [want, got] = [await native(given, {}, question), await native(file, {}, question)];
    const same = want.text !== '' && got.text === want.text && got.tokens === want.tokens;
    return `${same ? 'ok  ' : 'FAIL'} native: ${JSON.stringify(got)}${same ? '' : `, of the file itself ${JSON.stringify(want)}`}`;
  } catch (e) {
    return `FAIL native: ${e.message}`;
  }
}

/** A line of the job's summary, where CI keeps one. */
const summarize = (line) => {
  if (process.env.GITHUB_STEP_SUMMARY) appendFileSync(process.env.GITHUB_STEP_SUMMARY, `${line}\n`);
};

/** Models whose template could not be probed at all: unlike any outcome of a probe, a failure. */
let unprobed = 0;
/** Whether `file`'s chat template renders offered tools: one line, printed and summarized. */
function reportTemplateTools(name, file) {
  let line;
  try {
    line = execFileSync(resolve(templateTools), [file], { encoding: 'utf8', timeout: MINUTE }).trim();
  } catch (e) {
    unprobed += 1;
    line = `probe failed: ${e.message.replace(/\s+/g, ' ')}`;
  }
  console.log(`template tools: ${line}`);
  summarize(`- **${name}**: ${line}`);
}

let asked = 0;
let failed = 0;
const report = (result) => {
  console.log(result);
  asked += 1;
  failed += result.startsWith('ok') ? 0 : 1;
};
if (templateTools !== undefined) summarize('### Offered tools in chat templates\n');
if (!positionals.length) throw new Error('no model named');
for (const model of positionals.map((name) => name === MAMBA.name ? MAMBA : pickModels([name])[0])) {
  // Alone in its folder, which `bfi serve` takes as its store.
  const dir = resolve(values.dir, model.name);
  mkdirSync(dir, { recursive: true });
  const given = await fetchModel(model, dir);
  const file = values.quantize !== undefined ? copied(given, model.name) : given;
  console.log(`\n== ${model.name} (${model.file}${file === given ? '' : ', copied by llama-quantize'})`);
  if (templateTools !== undefined) reportTemplateTools(model.name, given);
  for (const question of QUESTIONS[model.name] ?? [LONG, SHORT]) {
    if (file !== given) report(await compareNative(file, given, question));
    for (const kind of Object.keys(KERNELS)) report(await compare(file, given, kind, question));
  }
}
console.log(`\n${failed} of ${asked} comparisons failed, ${killed} probes killed`);
if (unprobed) console.log(`${unprobed} chat templates could not be probed`);
process.exitCode = failed || unprobed ? 1 : 0;
