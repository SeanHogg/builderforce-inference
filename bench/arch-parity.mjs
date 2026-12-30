// Greedy-equivalence check of bfi against llama.cpp, one GGUF per architecture family
// (.github/workflows/arch-parity.yml, COM-G042).
//
// Per model and prompt (parity-prompts.mjs): start llama.cpp's prebuilt `llama-server`, tokenize
// the prompt there (`/tokenize`, BOS per the GGUF) and decode N tokens greedily, one
// `/completion` per token, reading the most likely tokens' log-probabilities (`n_probs`). The
// next id is the most likely token of those RAW logits, not the sampler's pick, which is forced
// to a harmless token (parity-llama.mjs). Then:
//   - `greedy_ids` runs on the SAME prompt ids, greedily, and again teacher-forced on
//     llama.cpp's ids, printing its log-probs of llama.cpp's candidates at every step;
//   - llama.cpp runs teacher-forced on its own ids under each CONTROLS configuration, and once
//     more on the same GGUF with its weights dequantized to float (the reference).
// The verdict rule (identical / drift / within-noise / different: is bfi as close to the
// reference as llama.cpp is?) is in parity-verdict.mjs. bfi's own tokenization of the prompt is
// compared too and reported apart, so a tokenizer gap is not read as a model gap (or hidden by
// one). So is its rendering of a chat prompt with the GGUF's own template (TEMPLATE_GAPS).
//
// Run: node bench/arch-parity.mjs --server <llama-server> --bfi <greedy_ids> --threads 4
//        --model llama=/m/smollm2.gguf --model gemma3=/m/gemma.gguf [--prompts past-8k] [--n 32]
//        [--out parity-out]
// A row that could not be measured (a server that died, a time limit, runs that cannot be judged
// by) is NO RESULT: neither a pass nor a difference. It fails the run too. The report lists every
// expected row from the start and is saved after each one, so a run that is stopped says which
// rows it did not get to.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { cpus, tmpdir } from 'node:os';
import { join } from 'node:path';

import { kv, spawnCapture } from './engines-bench.mjs';
import { llamaArgsOf } from './models.mjs';
import { detectionTable } from './parity-calibrate.mjs';
import { controlRuns, llamaRuns, referenceRun, topOf } from './parity-llama.mjs';
import { PROMPTS, contextFor, promptsFor } from './parity-prompts.mjs';
import { CONTROLS, ERROR_FACTORS, candidatesOf, closeness, firstDivergence, fmt, judge, ratiosOf, runsFault, stepWarnings } from './parity-verdict.mjs';

export { firstDivergence, topOf };

export const N_TOKENS = 32;
/** The most greedy_ids may take for one prompt. */
const BFI_LIMIT_MS = 60 * 60_000;

/**
 * Models whose chat bfi is known to render unlike llama.cpp: `why`, and what bfi `renders` for
 * one user message. Such a row warns. It fails on any other wrong rendering, and once the
 * renderings match, so that a fixed gap leaves this list.
 */
export const TEMPLATE_GAPS = {
  'llama-mistral': {
    why: 'policy: the GGUF has no chat template, for which llama.cpp uses ChatML and bfi plain "role: content" lines',
    renders: (content) => `user: ${content}\nassistant:\n`,
  },
};

/**
 * How bfi's rendering of `llama`'s chat compares: `{ label, ok, gap }`. `label` names the
 * rendering of llama.cpp's it equals, and `gap` is why a listed model differs, in the way listed.
 */
export function templateCheck(name, llama, bfi, gaps = TEMPLATE_GAPS) {
  if (!llama.messages) return { label: '-', ok: true };
  const same = Object.entries(llama.renderings).filter(([, text]) => text === bfi.rendered).map(([which]) => which);
  const gap = gaps[name.split('/')[0]];
  if (!same.length) return gap?.renders(llama.messages[0].content) === bfi.rendered ? { label: 'KNOWN GAP', ok: true, gap: gap.why } : { label: 'DIFFERENT', ok: false };
  const label = same.length === Object.keys(llama.renderings).length ? 'identical' : `identical (${same.join(', ')})`;
  return gap ? { label: `${label}, but listed in TEMPLATE_GAPS`, ok: false } : { label, ok: true };
}

export function parseParityArgs(argv) {
  const o = { server: '', bfi: '', model: [], threads: 4, n: N_TOKENS, out: 'parity-out', prompts: [] };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i];
    if (!k.startsWith('--')) throw new Error(`unexpected argument ${k}`);
    const v = argv[++i];
    if (v === undefined) throw new Error(`missing value for ${k}`);
    const key = k.slice(2);
    if (key === 'model') o.model.push(kv(v));
    else if (key === 'prompts') o.prompts = v.split(/\s+/).filter(Boolean);
    else if (key === 'threads' || key === 'n') o[key] = Number(v);
    else if (key === 'server' || key === 'bfi' || key === 'out') o[key] = v;
    else throw new Error(`unknown option ${k}`);
  }
  // Rows are kept by name: a second one would replace the first, a failure included.
  for (const [what, names] of [['model', o.model.map(([name]) => name)], ['prompt', o.prompts]]) {
    const twice = names.find((name, i) => names.indexOf(name) !== i);
    if (twice !== undefined) throw new Error(`${what} ${twice} is given twice`);
  }
  if (!o.server || !o.bfi || o.model.length === 0) throw new Error('--server, --bfi and at least one --model are required');
  return o;
}

/**
 * One model's verdicts. With `llama.steps`, `bfi.forced` and `reference` the log-probs are
 * judged; without them the verdict is `unmeasured`. Runs that cannot be judged by throw.
 */
export function compareRun(name, llama, bfi, controls = [], reference = null) {
  const gen = firstDivergence(llama.generated, bfi.generated);
  const tok = firstDivergence(llama.prompt, bfi.tokenized);
  // Up to and including the first divergence both bfi passes saw the same context.
  const upTo = gen === -1 ? bfi.generated.length : gen + 1;
  const unstable = (bfi.forced ?? []).slice(0, upTo).findIndex((f, i) => f.argmax !== bfi.generated[i]);
  if (unstable !== -1) throw new Error(`bfi's two passes disagree at token ${unstable}: ${bfi.generated[unstable]} vs ${bfi.forced[unstable].argmax}`);
  const numbers = llama.steps && bfi.forced && reference ? closeness(llama, bfi, controls, reference) : null;
  const fault = numbers && runsFault(llama, controls, reference, numbers);
  if (fault) throw new Error(fault);
  const verdict = judge(gen, numbers);
  const template = templateCheck(name, llama, bfi);
  return {
    name,
    ...verdict,
    candidateOnly: verdict.candidateOnly && tok === -1 && template.ok,
    generatedEqual: gen === -1,
    tokenizerEqual: tok === -1,
    template,
    divergesAt: gen,
    tokenizerDivergesAt: tok,
    closeness: numbers,
    llama,
    bfi,
  };
}

const VERDICT = {
  identical: { label: 'identical', passes: true },
  drift: { label: 'DRIFT (identical ids, log-probs off)', passes: false },
  'within-noise': { label: 'WITHIN NOISE (ids differ)', passes: true },
  different: { label: 'DIFFERENT', passes: false },
  unmeasured: { label: 'UNMEASURED', passes: false },
};

/** What the report calls the verdict of `r`. */
const labelOf = (r) => VERDICT[r.verdict].label + (r.candidateOnly ? ', candidate only' : '');

/** A run fails without a result, on a verdict that does not pass, or another prompt: other ids, or a chat rendering that templateCheck refuses. */
export const failed = (r) => Boolean(r.error) || !VERDICT[r.verdict].passes || !r.tokenizerEqual || !r.template.ok;

/** One line per step of `r` that is over the warning factor, and its known template gap; neither changes the verdict. */
export function warningsOf(r) {
  if (!r.closeness) return [];
  const { stepWarning, step } = ERROR_FACTORS;
  const gap = r.template?.gap ? [`${r.name}: bfi renders the chat unlike llama.cpp (${r.template.gap})`] : [];
  return gap.concat(stepWarnings(r.closeness).map(({ at, ratio }) => `${r.name}: bfi's error at step ${at} is ${ratio.toFixed(2)} x llama.cpp's (warns over ${stepWarning} x, fails over ${step} x)`));
}

export function toMarkdown(results, meta) {
  const lines = [
    '## bfi vs llama.cpp greedy equivalence',
    '',
    `${meta.n} greedy tokens per prompt, llama.cpp ${meta.llamaTag ?? '?'}, on ${meta.cpu ?? 'an unknown CPU'}`,
    '',
    `Error = |log-prob - the reference's| over llama.cpp's own ids; the reference is the same weights as floats, run by llama.cpp. Errors are means over candidates. bfi may have at most ${ERROR_FACTORS.mean} × the error of llama.cpp's worst run over the whole run, ${ERROR_FACTORS.step} × at any step (a warning over ${ERROR_FACTORS.stepWarning} ×), and ${ERROR_FACTORS.candidate} × the largest single error, or the step's limit if that is more, on any candidate. The step shown is bfi's nearest to its limit.`,
    '',
    '| model/prompt | generated ids | first diverging token | prompt tokenization | reference | bfi mean error | llama.cpp mean error | limit | bfi step | its error | limit | chat rendering | llama.cpp max error | bfi max error |',
    '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|',
  ];
  const notes = [];
  for (const r of results) {
    if (r.error) {
      lines.push(`| ${r.name} | NO RESULT: ${r.error.replace(/\|/g, '/').replace(/\s*[\r\n]+\s*/g, ' ')} |${' |'.repeat(12)}`);
      continue;
    }
    const c = r.closeness;
    const near = c?.steps.reduce((a, b) => (b.error / b.limit > a.error / a.limit ? b : a));
    const cells = [fmt(c?.bfi.mean), fmt(c?.worstMean), fmt(c?.meanLimit), near?.at ?? '-', fmt(near?.error), fmt(near?.limit), r.template.label, fmt(c?.worstMax), fmt(c?.bfi.max)];
    lines.push(`| ${r.name} | ${labelOf(r)} | ${r.divergesAt === -1 ? '-' : r.divergesAt} | ${r.tokenizerEqual ? 'identical' : 'DIFFERENT'} | ${c?.referenceType ?? '-'} | ${cells.join(' | ')} |`);
    notes.push(...describe(r));
  }
  if (results.some((r) => r.candidateOnly)) lines.push('', '"candidate only": one candidate is all that is over a limit in that row. It fails; the header of bench/parity-verdict.mjs says what to run next.');
  const warnings = results.flatMap(warningsOf).map((w) => `- WARNING ${w}`);
  const flagged = Object.entries(meta.llamaArgs ?? {}).filter(([, args]) => args.length);
  const flags = flagged.map(([name, args]) => `- ${name}: every llama.cpp run had ${args.join(' ')}, the plain one too; a control with only that repeats the plain run`);
  return [...lines, '', ...warnings, ...flags, ...notes].join('\n') + '\n';
}

/** The details behind one row: every run's error, every differing choice, why it failed. */
export function describe(r) {
  const c = r.closeness;
  if (!c) return [];
  const out = [...c.llama, { name: 'bfi', exercised: true, ...c.bfi }].map(
    (e) => `${e.name}${e.exercised ? '' : ' (not exercised: bit-identical to the plain run)'} vs reference: max error ${fmt(e.max)} at step ${e.maxStep}, token ${e.maxId}, mean error ${fmt(e.mean)} (${e.compared} compared, ${e.missing} missing)`,
  );
  for (const { at, llama, bfi, margins } of c.disagreements) {
    const exact = margins.find((m) => m.name === 'reference').margin;
    const agrees = exact === null ? 'unknown' : exact === 0 ? 'neither' : exact > 0 ? 'llama.cpp' : 'bfi';
    out.push(`at token ${at} llama.cpp picks ${llama}, bfi picks ${bfi}; the reference agrees with ${agrees}. ${llama} over ${bfi} by: ${margins.map((m) => `${m.name} ${fmt(m.margin)}`).join(', ')}`);
  }
  out.push(...r.reasons.map((why) => `${labelOf(r)}: ${why}`));
  if (!r.template.label.startsWith('identical') && r.llama.messages) out.push(`llama.cpp renders the chat as ${JSON.stringify(r.llama.renderings)}, bfi as ${JSON.stringify(r.bfi.rendered)}`);
  return [`${r.llama.prompt.length} prompt tokens`, ...out].map((line) => `- ${r.name}: ${line}`);
}

/** What greedy_ids says of `llama`'s prompt and ids; throws unless it ran on exactly those. */
export async function bfiRun(o, gguf, llama, run = spawnCapture) {
  const candidates = candidatesOf(llama.steps).map((step) => step.map((t) => t.id).join(','));
  const args = [gguf, '--prompt', llama.text, '--ids', llama.prompt.join(','), '-n', String(o.n)];
  args.push('--force', llama.generated.join(','), '--candidates', candidates.join(';'));
  if (llama.messages) args.push('--messages', JSON.stringify(llama.messages));
  const r = await run(o.bfi, args, process.env, BFI_LIMIT_MS);
  if (r.code === null) throw new Error(`greedy_ids was killed after ${Math.round(r.seconds)} s (at most ${BFI_LIMIT_MS / 1000})`);
  if (r.code !== 0) throw new Error(`greedy_ids exited ${r.code}: ${r.err.trim().slice(-400)}`);
  const bfi = JSON.parse(r.out.trim().split('\n').pop());
  const at = firstDivergence(llama.prompt, bfi.input);
  if (at !== -1) throw new Error(`greedy_ids ran on another prompt: token ${at} is ${bfi.input[at]}, given ${llama.prompt[at]}`);
  if (bfi.generated.length !== o.n || bfi.forced.length !== o.n) throw new Error(`greedy_ids gave ${bfi.generated.length} ids and ${bfi.forced.length} forced steps, ${o.n} asked for`);
  return bfi;
}

/** What modelResults runs the engines with. */
const TOOLS = { llamaRuns, controlRuns, referenceRun, bfiRun };

/** One model over `prompts`, a result each as it is done: `{ name, error }` for a prompt without one. */
export async function* modelResults(options, model, gguf, prompts, scratch, tools = TOOLS) {
  const o = { ...options, context: contextFor(prompts), llamaArgs: llamaArgsOf(model) };
  const llamas = await tools.llamaRuns(o, gguf, prompts);
  const controls = await tools.controlRuns(o, gguf, llamas);
  const reference = await tools.referenceRun(o, gguf, llamas, scratch);
  for (const [i, llama] of llamas.entries()) {
    const name = `${model}/${llama.name}`;
    const own = { controls: controls.map((c) => ({ name: c.name, steps: c.steps[i] })), reference: { type: reference.type, steps: reference.steps[i] } };
    try {
      const bfi = await tools.bfiRun(o, gguf, llama);
      yield { ...compareRun(name, llama, bfi, own.controls, own.reference), ...own };
    } catch (e) {
      yield { name, error: e.message };
    }
  }
}

/** The results of `rows`, and `{ name, error }` for each of `names` that had none when it threw or ended. */
export async function* withEveryRow(names, rows) {
  const left = new Set(names);
  let error = 'the run ended without this row';
  try {
    for await (const r of rows) {
      left.delete(r.name);
      yield r;
    }
  } catch (e) {
    error = e.message;
  }
  for (const name of left) yield { name, error };
}

/** One result on the console, its ids too where the engines differ. */
function print(r) {
  if (r.error) return console.error(`${r.name}: NO RESULT: ${r.error}`);
  console.log(`${r.name}: generated ${r.verdict}${r.generatedEqual ? '' : ` (differ at ${r.divergesAt})`}; tokenizer ${r.tokenizerEqual ? 'identical' : `differs at ${r.tokenizerDivergesAt}`}`);
  console.log(describe(r).join('\n'));
  for (const w of warningsOf(r)) console.log(`::warning title=arch-parity::${w}`); // an annotation on the CI run
  if (!r.generatedEqual) console.log(`  llama.cpp ${JSON.stringify(r.llama.generated)}\n  bfi       ${JSON.stringify(r.bfi.generated)}`);
  if (!r.tokenizerEqual) console.log(`  llama.cpp prompt ${JSON.stringify(r.llama.prompt)}\n  bfi prompt       ${JSON.stringify(r.bfi.tokenized)}`);
}

/** Write what is known so far. */
function save(o, results, seconds) {
  // Beside the controls' flags, those that every run of a model had, the plain one too.
  const llamaArgs = Object.fromEntries(o.model.map(([name]) => [name, llamaArgsOf(name)]));
  const meta = { cpu: cpus()[0]?.model, prompts: PROMPTS, seconds, n: o.n, llamaTag: process.env.LLAMA_TAG, errorFactors: ERROR_FACTORS, controls: CONTROLS, llamaArgs };
  const measured = results.filter((r) => r.closeness);
  writeFileSync(join(o.out, 'results.json'), JSON.stringify({ meta, results }, null, 2));
  // What a calibration reads (parity-calibrate.mjs), without the log-probs that make results.json large.
  writeFileSync(join(o.out, 'ratios.json'), JSON.stringify({ meta, ratios: measured.map(ratiosOf) }));
  const detection = detectionTable(measured, (r) => r.name.split('/')[0]);
  writeFileSync(join(o.out, 'results.md'), `${toMarkdown(results, meta)}\n${detection}\n`);
}

/** Every model over its prompts, saved to `o.out` as it goes. Whether all rows passed. */
export async function runParity(o, rowsOf = modelResults) {
  const prompts = promptsFor(o.prompts);
  const nameOf = (model) => (p) => `${model}/${p.name}`;
  mkdirSync(o.out, { recursive: true });
  const scratch = mkdtempSync(join(tmpdir(), 'arch-parity-'));
  // A row that is not there when the run is stopped has no result, and the report says so.
  const rows = new Map(o.model.flatMap(([model]) => prompts.map(nameOf(model))).map((name) => [name, { name, error: 'the run was stopped before this row was done' }]));
  const seconds = {};
  const saveAll = () => save(o, [...rows.values()], seconds);
  saveAll();
  for (const [model, gguf] of o.model) {
    const t0 = Date.now();
    for await (const r of withEveryRow(prompts.map(nameOf(model)), rowsOf(o, model, gguf, prompts, scratch))) {
      seconds[model] = Math.round((Date.now() - t0) / 1000);
      print(r);
      rows.set(r.name, r);
      saveAll();
    }
    console.log(`${model}: ${seconds[model]} s`);
  }
  rmSync(scratch, { recursive: true, force: true });
  const results = [...rows.values()];
  const [none, bad] = [results.filter((r) => r.error), results.filter((r) => !r.error && failed(r))];
  if (none.length) console.error(`no result: ${none.map((r) => r.name).join(', ')}`);
  if (bad.length) console.error(`parity failed: ${bad.map((r) => r.name).join(', ')}`);
  return none.length + bad.length === 0;
}

if (process.argv[1]?.endsWith('arch-parity.mjs')) {
  const passed = await runParity(parseParityArgs(process.argv.slice(2)));
  process.exit(passed ? 0 : 1);
}
