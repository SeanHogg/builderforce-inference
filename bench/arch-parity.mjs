// Greedy-equivalence check of bfi against llama.cpp, one GGUF per architecture family
// (.github/workflows/arch-parity.yml, COM-G042).
//
// Per model: start llama.cpp's prebuilt `llama-server` on it, tokenize the fixed prompt there
// (`/tokenize`, BOS per the GGUF) and decode N tokens greedily, one `/completion` per token,
// reading the most likely tokens' log-probabilities (`n_probs`). The next id is the most
// likely token of those RAW logits, not the sampler's pick, which is forced to a harmless
// token (parity-llama.mjs). Then:
//   - `greedy_ids` runs on the SAME prompt ids, greedily, and again teacher-forced on
//     llama.cpp's ids, printing its log-probs of llama.cpp's candidates at every step;
//   - llama.cpp runs teacher-forced on its own ids under each CONTROLS configuration: how much
//     it differs from itself is the only source of the tolerance.
// The verdict rule (identical / drift / near-tie / different) is in parity-verdict.mjs. bfi's own
// tokenization of the prompt is compared too and reported apart, so a tokenizer gap is not
// read as a model gap (or hidden by one).
//
// Run: node bench/arch-parity.mjs --server <llama-server> --bfi <greedy_ids> --threads 4
//        --model llama=/m/smollm2.gguf --model gemma3=/m/gemma.gguf [--n 32] [--out parity-out]
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { kv, spawnCapture } from './engines-bench.mjs';
import { controlRuns, controlServers, llamaRun, topOf } from './parity-llama.mjs';
import { CONTROLS, TOLERANCE_FACTOR, candidatesOf, closeness, firstDivergence, fmt, judge } from './parity-verdict.mjs';

export { firstDivergence, topOf };

export const PROMPT = 'The capital of France is';
export const N_TOKENS = 32;

export function parseParityArgs(argv) {
  const o = { server: '', bfi: '', model: [], threads: 4, n: N_TOKENS, out: 'parity-out' };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i];
    if (!k.startsWith('--')) throw new Error(`unexpected argument ${k}`);
    const v = argv[++i];
    if (v === undefined) throw new Error(`missing value for ${k}`);
    const key = k.slice(2);
    if (key === 'model') o.model.push(kv(v));
    else if (key === 'threads' || key === 'n') o[key] = Number(v);
    else if (key === 'server' || key === 'bfi' || key === 'out') o[key] = v;
    else throw new Error(`unknown option ${k}`);
  }
  if (!o.server || !o.bfi || o.model.length === 0) throw new Error('--server, --bfi and at least one --model are required');
  return o;
}

/**
 * One model's verdicts. With `llama.steps`, `bfi.forced` and `controls` the log-probs are
 * compared too; without them a differing id is `different` (nothing shows it is a near-tie).
 */
export function compareRun(name, llama, bfi, controls = []) {
  const gen = firstDivergence(llama.generated, bfi.generated);
  const tok = firstDivergence(llama.prompt, bfi.tokenized);
  // Up to and including the first divergence both bfi passes saw the same context.
  const upTo = gen === -1 ? bfi.generated.length : gen + 1;
  const unstable = (bfi.forced ?? []).slice(0, upTo).findIndex((f, i) => f.argmax !== bfi.generated[i]);
  if (unstable !== -1) throw new Error(`bfi's two passes disagree at token ${unstable}: ${bfi.generated[unstable]} vs ${bfi.forced[unstable].argmax}`);
  const numbers = llama.steps && bfi.forced ? closeness(llama, bfi, controls) : null;
  return {
    name,
    ...judge(gen, numbers),
    generatedEqual: gen === -1,
    tokenizerEqual: tok === -1,
    divergesAt: gen,
    tokenizerDivergesAt: tok,
    closeness: numbers,
    llama,
    bfi,
  };
}

/** A drift from a tolerance that is not sound: reported, but nothing to fail the job on. */
export const warned = (r) => r.verdict === 'drift' && !r.closeness.sound;

/** A run fails on an error, a `different` verdict, a `drift` it can judge, or a tokenization difference. */
export const failed = (r) => Boolean(r.error) || r.verdict === 'different' || (r.verdict === 'drift' && !warned(r)) || !r.tokenizerEqual;

const VERDICT_LABEL = { identical: 'identical', drift: 'DRIFT (identical ids, log-probs outside tolerance)', 'near-tie': 'NEAR-TIE (ids differ)', different: 'DIFFERENT' };

export function toMarkdown(results, meta) {
  const yes = (b) => (b ? 'identical' : 'DIFFERENT');
  const lines = [
    '## bfi vs llama.cpp greedy equivalence',
    '',
    `prompt ${JSON.stringify(meta.prompt)}, ${meta.n} greedy tokens, llama.cpp ${meta.llamaTag ?? '?'}`,
    '',
    `Δ = |log-prob difference| against llama.cpp over its own ids. Tolerance = ${TOLERANCE_FACTOR} × the largest Δ of llama.cpp against itself, for the max and the mean Δ apart. Both margins of a differing token are held to the max Δ's tolerance. It is sound only if a control changed the weight matmuls; otherwise a drift is a warning.`,
    '',
    '| model | generated ids | first diverging token | prompt tokenization | bfi max Δ | llama.cpp self max Δ | tolerance | bfi mean Δ | llama.cpp self mean Δ | mean tolerance | tolerance sound | llama.cpp margin | bfi margin |',
    '|---|---|---|---|---|---|---|---|---|---|---|---|---|',
  ];
  const notes = [];
  for (const r of results) {
    if (r.error) {
      lines.push(`| ${r.name} | ERROR: ${r.error.replace(/\|/g, '/')} |${' |'.repeat(11)}`);
      continue;
    }
    const c = r.closeness;
    const cells = [c?.bfi.max, c?.selfMax, c?.tolerance, c?.bfi.mean, c?.selfMean, c?.meanTolerance].map(fmt);
    cells.push(c ? (c.sound ? 'yes' : 'NO') : '-', ...[c?.competing?.llamaMargin, c?.competing?.bfiMargin].map(fmt));
    lines.push(`| ${r.name} | ${VERDICT_LABEL[r.verdict]} | ${r.divergesAt === -1 ? '-' : r.divergesAt} | ${yes(r.tokenizerEqual)} | ${cells.join(' | ')} |`);
    notes.push(...describe(r));
  }
  return [...lines, '', ...notes].join('\n') + '\n';
}

/** One control's line: its difference from the base run, or why it says nothing. */
function describeControl(k) {
  if (k.error) return `${k.name} not run: ${k.error}`;
  const numbers = `max Δ ${fmt(k.max)}, mean Δ ${fmt(k.mean)} (${k.compared} compared, ${k.missing} missing)`;
  return `${k.name} vs itself: ${k.exercised ? numbers : `not exercised, ${numbers}`}`;
}

const REASON_LABEL = { drift: 'outside tolerance', different: 'not a near-tie' };

/** The details behind one row: the control runs, the competing tokens, why it failed. */
export function describe(r) {
  const c = r.closeness;
  if (!c) return [];
  const out = c.controls.map((k) => `- ${r.name}: llama.cpp ${describeControl(k)}`);
  if (!c.sound) out.push(`- ${r.name}: the tolerance is NOT SOUND: no control changed this model's weight matmuls`);
  out.push(`- ${r.name}: bfi max Δ ${fmt(c.bfi.max)} at step ${c.bfi.maxStep}, token ${c.bfi.maxId} (${c.bfi.compared} compared, ${c.bfi.missing} missing)`);
  for (const { at, llama, bfi, llamaMargin, bfiMargin } of c.disagreements) {
    out.push(`- ${r.name}: at token ${at} llama.cpp picks ${llama} by ${fmt(llamaMargin)}, bfi picks ${bfi} by ${fmt(bfiMargin)}`);
  }
  for (const why of r.reasons) out.push(`- ${r.name}: ${REASON_LABEL[r.verdict]}: ${why}`);
  return out;
}

async function bfiRun(o, gguf, llama) {
  const candidates = candidatesOf(llama.steps).map((step) => step.map((t) => t.id).join(','));
  const args = [gguf, '--prompt', PROMPT, '--ids', llama.prompt.join(','), '-n', String(o.n)];
  args.push('--force', llama.generated.join(','), '--candidates', candidates.join(';'));
  const r = await spawnCapture(o.bfi, args);
  if (r.code !== 0) throw new Error(`greedy_ids exited ${r.code}: ${r.err.trim().slice(-400)}`);
  return JSON.parse(r.out.trim().split('\n').pop());
}

async function main() {
  const o = parseParityArgs(process.argv.slice(2));
  mkdirSync(o.out, { recursive: true });
  const variants = mkdtempSync(join(tmpdir(), 'arch-parity-'));
  const servers = controlServers(o.server, variants);
  const results = [];
  for (const [name, gguf] of o.model) {
    try {
      const llama = await llamaRun(o, gguf, PROMPT);
      const bfi = await bfiRun(o, gguf, llama);
      const controls = await controlRuns(o, gguf, llama, servers);
      const r = compareRun(name, llama, bfi, controls);
      results.push(r);
      console.log(`${name}: generated ${r.verdict}${r.generatedEqual ? '' : ` (differ at ${r.divergesAt})`}; tokenizer ${r.tokenizerEqual ? 'identical' : `differs at ${r.tokenizerDivergesAt}`}`);
      console.log(describe(r).join('\n'));
      if (!r.generatedEqual) console.log(`  llama.cpp ${JSON.stringify(llama.generated)}\n  bfi       ${JSON.stringify(bfi.generated)}`);
      if (!r.tokenizerEqual) console.log(`  llama.cpp prompt ${JSON.stringify(llama.prompt)}\n  bfi prompt       ${JSON.stringify(bfi.tokenized)}`);
    } catch (e) {
      console.error(`${name}: ${e.message}`);
      results.push({ name, error: e.message });
    }
  }
  rmSync(variants, { recursive: true, force: true });
  const meta = { prompt: PROMPT, n: o.n, llamaTag: process.env.LLAMA_TAG, toleranceFactor: TOLERANCE_FACTOR, controls: CONTROLS };
  writeFileSync(join(o.out, 'results.json'), JSON.stringify({ meta, results }, null, 2));
  writeFileSync(join(o.out, 'results.md'), toMarkdown(results, meta));
  const unsure = results.filter(warned);
  if (unsure.length) console.warn(`parity warning, log-probs outside a tolerance that is not sound: ${unsure.map((r) => r.name).join(', ')}`);
  const bad = results.filter(failed);
  if (bad.length) {
    console.error(`parity failed: ${bad.map((r) => r.name).join(', ')}`);
    process.exit(1);
  }
}

if (process.argv[1]?.endsWith('arch-parity.mjs')) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}
