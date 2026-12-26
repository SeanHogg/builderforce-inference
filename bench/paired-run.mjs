#!/usr/bin/env node
// The run that decides whether the AMX prefill kernels land: the engines, files and cells of
// bench/paired-rule.mjs, each run its own process, ROUNDS interleaved rounds, the engine order reversed
// every other round. No run is redone or left out. The first run that ends the bench
// (`endsBench`) stops it. The other load on the machine is sampled before each run, for the reader only.
//
// Usage (Linux):
//   node bench/paired-run.mjs --out out --threads 2 --new /p/bfi --new-commit <sha> --base /p/bfi-base \
//     --base-commit <sha> --llamacpp /p/llama-bench --ik /p/llama-bench --q4 /m/Q4_K_M.gguf --q8 /m/Q8_0.gguf
//
// Writes runs.json after every run, and rule.md at the end. Each run is also a line of the log. Exits 0 for a
// decision ('lands', 'lost', 'undecided'), 1 for none.
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus } from 'node:os';
import { join } from 'node:path';
import { machineBusyPct, median, parseBenchOutput, roundOrder, spawnCapture, stats } from './engines-bench.mjs';
import { AMX_GROUPS, BASE, CELLS, decide, ENGINES, endsBench, gains, loses, MODELS, OFF, ON, pairCells, percent, ROUNDS } from './paired-rule.mjs';
import { lengthCommand, parseLengthRun } from './prefill-lengths.mjs';

const LOAD_MS = 300;

/// The command of one run: tg128 the way llama-bench times it, or a prefill of the cell's length.
export function cellCommand(engine, exe, gguf, cell, threads) {
  if (cell !== 'tg128') return lengthCommand(engine, exe, gguf, Number(cell.slice(2)), threads);
  return engine.startsWith('bfi') ? [exe, 'bench', gguf, '--pp', '4', '--tg', '128'] : [exe, '-m', gguf, '-p', '0', '-n', '128', '-t', String(threads), '-r', '1'];
}

/// `{ value, groups, tokens }` of a run's output: tok/s, the prefill kernels a bfi build says it
/// chose, and the prompt tokens it read (null where not printed).
/// Output that cannot be read is no value.
export function parseCell(engine, cell, out, err) {
  try {
    return readCell(engine, cell, out, err);
  } catch (e) {
    return { value: null, groups: null, tokens: null, error: `unreadable output: ${e.message}` };
  }
}

function readCell(engine, cell, out, err) {
  if (cell === 'tg128') {
    const t = parseBenchOutput(out);
    return { value: (engine.startsWith('bfi') ? t.tg_lb : t.tg) ?? null, groups: out.match(/^prefill groups: (\S+)/m)?.[1] ?? null, tokens: null };
  }
  const json = JSON.parse(out.split('\n').find((l) => l.startsWith('{')) ?? '{}');
  return { value: parseLengthRun(out, err, Number(cell.slice(2))).pp, groups: json.prefillGroups ?? null, tokens: json.ppPromptTokens ?? null };
}

/// Every run in order, until one ends the bench. `measure(engine, model, cell)` gives a run's fields.
export async function runAll(measure, log = () => {}) {
  const runs = [];
  for (let round = 1; round <= ROUNDS; round++) {
    for (const model of MODELS) {
      for (const cell of CELLS) {
        for (const engine of roundOrder(ENGINES, round)) {
          const run = { round, model, cell, engine, ...(await measure(engine, model, cell)) };
          runs.push(run);
          log(run);
          if (endsBench(run)) return runs;
        }
      }
    }
  }
  return runs;
}

const range = (v) => {
  if (!v.length) return 'unmeasured';
  const s = stats(v);
  return `${s.median.toFixed(1)} (${s.min.toFixed(1)}-${s.max.toFixed(1)})`;
};

function pairTable(runs, next, base) {
  const rows = pairCells(runs, next, base).map((c) => `| ${c.model} | ${c.cell} | ${c.wins} | ${c.losses} | ${percent(c.change)} | ${loses(c) ? 'loses' : gains(c) ? 'gains' : 'neither'} |`);
  return [`## ${next} against ${base}, the cells with all ${ROUNDS} rounds`, '', '| Model | Cell | Rounds faster | Rounds slower | Median change | Rule |', '|---|---|---|---|---|---|', ...rows, ''];
}

/// `active` for a build: 'yes' or 'no' when every run says the same, else 'unknown'.
export function amxActive(runs, engine) {
  const said = new Set(runs.filter((r) => r.engine === engine).map((r) => r.groups));
  if (said.size !== 1 || said.has(null)) return 'unknown';
  return said.has(AMX_GROUPS) ? 'yes' : 'no';
}

export function report(runs, { verdict, reason }, meta) {
  const L = [`# AMX prefill rule: ${verdict}`, '', reason, ''];
  L.push('| Fact | Value |', '|---|---|', ...Object.entries(meta).map(([k, v]) => `| ${k} | ${v} |`));
  for (const e of [ON, OFF]) L.push(`| AMX active, ${e} | ${amxActive(runs, e)} |`);
  L.push(`| AMX active, ${BASE} | no AMX code in this commit |`, '');
  L.push(...pairTable(runs, ON, OFF), ...pairTable(runs, OFF, BASE));
  L.push('## tok/s, median (min-max)', '', `| Model | Cell | Tokens a call | ${ENGINES.join(' | ')} |`, `|---|---|---|${'---|'.repeat(ENGINES.length)}`);
  for (const model of MODELS) {
    for (const cell of CELLS) {
      const of = (e) => runs.filter((r) => r.model === model && r.cell === cell && r.engine === e && r.value > 0);
      const tokens = cell === 'tg128' ? 1 : (of(ON)[0]?.tokens ?? 'unmeasured');
      L.push(`| ${model} | ${cell} | ${tokens} | ${ENGINES.map((e) => range(of(e).map((r) => r.value))).join(' | ')} |`);
    }
  }
  L.push('');
  L.push('## Other load before the runs, % of the machine (every run counts)', '', '| Round | Median | Most |', '|---|---|---|');
  for (let round = 1; round <= ROUNDS; round++) {
    const load = runs.filter((r) => r.round === round && Number.isFinite(r.load_pct)).map((r) => r.load_pct);
    if (load.length) L.push(`| ${round} | ${median(load).toFixed(1)} | ${Math.max(...load).toFixed(1)} |`);
  }
  return `${L.join('\n')}\n`;
}

const OPTIONS = ['out', 'threads', 'new', 'new-commit', 'base', 'base-commit', 'llamacpp', 'ik', 'q4', 'q8'];

export function parseRunArgs(argv) {
  const o = {};
  for (let i = 0; i < argv.length; i += 2) {
    const key = argv[i].replace(/^--/, '');
    if (!argv[i].startsWith('--') || !OPTIONS.includes(key) || argv[i + 1] === undefined) throw new Error(`bad option ${argv[i]}`);
    o[key] = argv[i + 1];
  }
  for (const k of OPTIONS) if (!o[k]) throw new Error(`missing --${k}`);
  return o;
}

async function main() {
  const o = parseRunArgs(process.argv.slice(2));
  const exe = { [ON]: o.new, [OFF]: o.new, [BASE]: o.base, llamacpp: o.llamacpp, ik_llama: o.ik };
  const gguf = { [MODELS[0]]: o.q4, [MODELS[1]]: o.q8 };
  const { BFI_AMX: _, ...env } = { ...process.env, BFI_THREADS: o.threads };
  const measure = async (engine, model, cell) => {
    const load_pct = await machineBusyPct(LOAD_MS);
    const [file, ...args] = cellCommand(engine, exe[engine], gguf[model], cell, o.threads);
    const run = await spawnCapture(file, args, engine === OFF ? { ...env, BFI_AMX: '0' } : env);
    const facts = { load_pct, seconds: run.seconds, exit: run.code };
    if (run.code !== 0) return { ...facts, value: null, error: `exit ${run.code}: ${run.err.slice(-300)}` };
    return { ...facts, ...parseCell(engine, cell, run.out, run.err) };
  };
  mkdirSync(o.out, { recursive: true });
  const sha = (path) => createHash('sha256').update(readFileSync(path)).digest('hex').slice(0, 16);
  const meta = {
    CPU: cpus()[0].model,
    Threads: o.threads,
    [`${ON} and ${OFF}`]: `${o['new-commit']}, binary ${sha(o.new)}`,
    [BASE]: `${o['base-commit']}, binary ${sha(o.base)}`,
    Started: new Date().toISOString(),
  };
  const kept = [];
  const runs = await runAll(measure, (r) => {
    console.log(JSON.stringify(r));
    kept.push(r);
    writeFileSync(join(o.out, 'runs.json'), JSON.stringify({ meta, runs: kept }));
  });
  const decision = decide(runs);
  const md = report(runs, decision, meta);
  writeFileSync(join(o.out, 'rule.md'), md);
  console.log(md);
  if (!['lands', 'lost', 'undecided'].includes(decision.verdict)) process.exitCode = 1;
}

if (process.argv[1]?.endsWith('paired-run.mjs')) await main();
