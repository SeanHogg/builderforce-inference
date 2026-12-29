#!/usr/bin/env node
// Side-by-side CPU benchmark of bfi against llama.cpp / ik_llama.cpp builds (pp512 + tg128).
//
// One script for every engine: an engine is `name=path`. Names starting with `bfi` are driven
// through `bfi bench <gguf> --pp N --tg N` (BFI_THREADS set); every other name is a
// `llama-bench` binary (`-m <gguf> -p N -n N -t T -r 1`). Per round, for each model, the engine
// order alternates (forward on odd rounds, reversed on even rounds) so no engine always runs
// first or last. Each cell gets `--rounds` samples; the output is JSON + markdown with the
// median, min, max and cv per cell plus a verdict per (engine pair, model, metric).
//
// Verdict bar: X is "faster" than Y only when min(X) > max(Y); "slower" only when
// max(X) < min(Y); anything else is "within spread". A cell with fewer than DEFAULT_MIN_SAMPLES
// clean samples gets "insufficient samples". Clean = not failed (exit, no row) and not loaded:
// other load (the machine's busy time minus the run's own) is sampled before, during (every
// LOAD_SAMPLE_MS) and after each run; a loaded run is redone, and one still loaded after its
// retries is excluded. A bfi tg run that stopped short is not redone for being short (greedy
// decode would stop at the same token), only for load or failure: its tg is excluded, its pp kept.
//
// Usage:
//   node bench/engines-bench.mjs --out out --threads 4 --rounds 5 \
//     --engine bfi_a=/p/bfi --engine bfi_b=/p/bfi2 --engine llamacpp_prebuilt=/p/llama-bench \
//     --model Qwen3-0.6B-Q4_K_M=/m/a.gguf --model Qwen3-0.6B-Q8_0=/m/b.gguf \
//     --pair bfi_b:bfi_a --pair bfi_a:llamacpp_prebuilt --meta runner=ubuntu-24.04
//
// No third-party dependencies. On Linux (/proc) other load is sampled before, during and after a
// run. Elsewhere it is checked before and after a run only: `during` is null, because the
// machine-wide CPU times there cannot be split between the engine and everything else.
import { spawn } from 'node:child_process';
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus } from 'node:os';
import { join } from 'node:path';

export const PP = 512;
export const TG = 128;
export const RUN_TIMEOUT_MS = 15 * 60 * 1000;
const MAX_ATTEMPTS = 3;
export const LOAD_LIMIT_PCT = 25; // a run with other load above this (before, during or after it) is redone (up to MAX_ATTEMPTS)
const LOAD_SAMPLE_MS = 1000; // other-load sampling interval while a run is in flight
export const DEFAULT_MIN_SAMPLES = 3; // the CLI's floor: clean samples a cell needs before a faster/slower verdict
const NO_MIN_SAMPLES = 1; // verdict()/buildReport() without a floor argument: any sample counts

export function parseArgs(argv) {
  const o = { engine: [], model: [], pair: [], meta: [], rounds: 5, threads: 0, out: 'bench-out' };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i];
    if (!k.startsWith('--')) throw new Error(`unexpected argument ${k}`);
    const key = k.slice(2);
    const v = argv[++i];
    if (v === undefined) throw new Error(`missing value for ${k}`);
    if (['engine', 'model', 'pair', 'meta'].includes(key)) o[key].push(v);
    else if (key === 'rounds' || key === 'threads') o[key] = Number(v);
    else if (key === 'out') o.out = v;
    else throw new Error(`unknown option ${k}`);
  }
  return o;
}

export const kv = (s) => {
  const i = s.indexOf('=');
  if (i < 1) throw new Error(`expected name=value, got ${s}`);
  return [s.slice(0, i), s.slice(i + 1)];
};

export function median(a) {
  const x = [...a].sort((p, q) => p - q);
  const n = x.length;
  if (n === 0) return NaN;
  return n % 2 ? x[(n - 1) / 2] : (x[n / 2 - 1] + x[n / 2]) / 2;
}

export function stats(a) {
  const n = a.length;
  if (n === 0) return { n: 0, median: NaN, min: NaN, max: NaN, cv_pct: NaN };
  const mean = a.reduce((s, v) => s + v, 0) / n;
  const sd = n > 1 ? Math.sqrt(a.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1)) : 0;
  return { n, median: median(a), min: Math.min(...a), max: Math.max(...a), cv_pct: mean ? (100 * sd) / mean : NaN };
}

/// `minSamples`: below it on either side the verdict is "insufficient samples" (main passes DEFAULT_MIN_SAMPLES).
export function verdict(x, y, minSamples = NO_MIN_SAMPLES) {
  if (!x || !y || !x.n || !y.n) return 'not run';
  if (x.n < minSamples || y.n < minSamples) return 'insufficient samples';
  if (x.min > y.max) return 'faster';
  if (x.max < y.min) return 'slower';
  return 'within spread';
}

/// pp/tg from the table row; `tg_generated` only when bfi printed its "generated N of M" shortfall line.
export function parseBenchOutput(text) {
  const pp = text.match(new RegExp(`\\|\\s*pp${PP}\\s*\\|\\s*([\\d.]+)`));
  const tg = text.match(new RegExp(`\\|\\s*tg${TG}\\s*\\|\\s*([\\d.]+)`));
  const short = text.match(new RegExp(`tg${TG}: generated (\\d+) of ${TG} requested`));
  // bfi's second tg row, timed the way llama-bench times tg (see docs/bench/tg-llama-bench-method.md).
  const lb = text.match(new RegExp(`\\|\\s*tg${TG} \\(llama-bench method\\)\\s*\\|\\s*([\\d.]+)`));
  // bfi's lines on which decode kernel each region shape runs (bfi_core::decode_step_report), for results.json.
  const steps = text.split(/\r?\n/).filter((l) => l.startsWith('decode step'));
  return {
    pp: pp ? Number(pp[1]) : null,
    tg: tg ? Number(tg[1]) : null,
    ...(short ? { tg_generated: Number(short[1]) } : {}),
    ...(lb ? { tg_lb: Number(lb[1]) } : {}),
    ...(steps.length ? { decode_steps: steps } : {}),
  };
}

/// One run's outcome: failed (exit or a missing row), short (a bfi tg run that stopped before
/// TG tokens: its tg is not a tg128 sample, its pp still is) and loaded (other load above the
/// limit before, during or after it).
export function classifyRun(code, parsed, loadPcts) {
  const short = parsed.tg_generated !== undefined;
  const failed = code !== 0 || parsed.pp === null || parsed.tg === null;
  const loaded = loadPcts.some((p) => (p ?? 0) > LOAD_LIMIT_PCT);
  return { failed, loaded, short };
}

/// Redo a failed or loaded run, up to MAX_ATTEMPTS; a run that failed twice is not going to pass.
/// Being short is no reason to redo one (greedy decode stops at the same token every time), but a
/// short run that was also loaded is redone for the load: its pp is still a sample.
export function shouldRetry({ failed, loaded }, attempt) {
  if (attempt >= MAX_ATTEMPTS || (!failed && !loaded)) return false;
  return !(failed && attempt >= 2);
}

/// Engine order for a round: forward on odd rounds, reversed on even ones.
export function roundOrder(names, round) {
  return round % 2 === 1 ? [...names] : [...names].reverse();
}

/// Busy % of the machine NOT spent by the benchmarked process, between two samples
/// `{ total, idle, child }` (jiffies from /proc/stat and the child's /proc/<pid>/stat).
export function otherBusyPct(a, b) {
  const dt = b.total - a.total;
  if (!(dt > 0) || b.child < a.child) return null; // child gone between samples: no reading
  const busy = dt - (b.idle - a.idle) - (b.child - a.child);
  return Math.round(1000 * Math.max(0, busy / dt)) / 10;
}

function readStat() {
  try {
    const f = readFileSync('/proc/stat', 'utf8').split('\n')[0].trim().split(/\s+/).slice(1).map(Number);
    const idle = f[3] + (f[4] || 0);
    return { total: f.reduce((s, v) => s + v, 0), idle };
  } catch {
    return null;
  }
}

/// utime + stime of a process (all its threads), in jiffies; 0 once it is gone or without one.
function childTicks(pid) {
  if (pid === undefined) return 0;
  try {
    const f = readFileSync(`/proc/${pid}/stat`, 'utf8');
    const rest = f.slice(f.lastIndexOf(')') + 2).split(' ');
    return Number(rest[11]) + Number(rest[12]);
  } catch {
    return 0;
  }
}

/// Without /proc: whole-machine CPU times. irq is left out: Windows already counts it in sys.
function osStat() {
  const sum = { total: 0, idle: 0 };
  for (const { times: t } of cpus()) {
    sum.total += t.user + t.nice + t.sys + t.idle;
    sum.idle += t.idle;
  }
  return sum.total > 0 ? sum : null;
}

/// A machine sample plus `pid`'s own ticks (none without a pid): the input of otherBusyPct.
/// Null for a measured process without /proc: its own CPU use would count as other load.
function loadSample(pid) {
  const s = readStat() ?? (pid === undefined ? osStat() : null);
  return s ? { ...s, child: childTicks(pid) } : null;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/// Machine busy % over `ms` with no benchmark running: the same math as during a run.
export async function machineBusyPct(ms = 2000) {
  const a = loadSample();
  if (!a) return null;
  await sleep(ms);
  const b = loadSample();
  return b ? otherBusyPct(a, b) : null;
}

export function loadavg() {
  try {
    return Number(readFileSync('/proc/loadavg', 'utf8').split(' ')[0]);
  } catch {
    return null;
  }
}

/// One measured run of engine `name` (a `bfi*` name runs `bfi bench --pp PP --tg TG` with
/// BFI_THREADS; any other is llama-bench `-t threads`), with the other load sampled while it is in
/// flight. Also the engine-path run of bench/decode-profile.mjs, so both measure the same command.
export function runOnce(name, exe, gguf, threads) {
  const isBfi = name.startsWith('bfi');
  const args = isBfi
    ? ['bench', gguf, '--pp', String(PP), '--tg', String(TG)]
    : ['-m', gguf, '-p', String(PP), '-n', String(TG), '-t', String(threads), '-r', '1'];
  const env = { ...process.env };
  if (isBfi) env.BFI_THREADS = String(threads);
  // Other load while the run is in flight: the machine's busy time minus the run's own.
  let during = null;
  let sampler;
  const onSpawn = (p) => {
    let prev = loadSample(p.pid);
    sampler = setInterval(() => {
      const cur = loadSample(p.pid);
      const pct = prev && cur ? otherBusyPct(prev, cur) : null;
      if (pct !== null) during = Math.max(during ?? 0, pct);
      prev = cur;
    }, LOAD_SAMPLE_MS);
  };
  return spawnCapture(exe, args, env, RUN_TIMEOUT_MS, onSpawn).then((r) => {
    clearInterval(sampler);
    return { ...r, during_load_pct: during, args };
  });
}

/// Run `exe args` to completion: `{ code, out, err, seconds }`. SIGKILLed after `timeoutMs`; a spawn
/// error is code -1 with the error text in `err`. `onSpawn(child)` runs once the process exists
/// (the engines bench starts its load sampler there). `options` are more of spawn's. Shared by
/// bench/decode-profile.mjs.
export function spawnCapture(exe, args, env = process.env, timeoutMs = RUN_TIMEOUT_MS, onSpawn = () => {}, options = {}) {
  return new Promise((resolve) => {
    const t0 = Date.now();
    const p = spawn(exe, args, { env, ...options });
    let out = '';
    let err = '';
    p.stdout.on('data', (d) => (out += d));
    p.stderr.on('data', (d) => (err += d));
    const timer = setTimeout(() => p.kill('SIGKILL'), timeoutMs);
    onSpawn(p);
    const done = (r) => {
      clearTimeout(timer);
      resolve({ out, err, seconds: (Date.now() - t0) / 1000, ...r });
    };
    p.on('close', (code) => done({ code }));
    p.on('error', (e) => done({ code: -1, err: String(e), seconds: 0 }));
  });
}

/// Stats per cell over the clean samples only: a failed run and a run still loaded after its
/// retries are counted but kept out of the stats and the verdicts; a short tg run keeps its pp.
/// The load columns cover every attempt (`tries`), the excluded ones included.
export function buildReport(meta, engines, models, samples, pairs, { minSamples = NO_MIN_SAMPLES } = {}) {
  const cells = {};
  for (const m of models) {
    cells[m] = {};
    for (const e of engines) {
      const all = samples.filter((s) => s.model === m && s.engine === e);
      const rows = all.filter((s) => !s.failed && !s.flagged_loaded);
      const tries = all.flatMap((s) => s.tries ?? [{ pre: s.pre_load_pct, during: s.during_load_pct }]);
      const pcts = (k) => tries.map((t) => t[k]).filter((x) => x !== null && x !== undefined);
      const pre = pcts('pre');
      const during = pcts('during');
      cells[m][e] = {
        pp512: stats(rows.map((r) => r.pp).filter((v) => v !== null)),
        tg128: stats(rows.filter((r) => !r.short_tg).map((r) => r.tg).filter((v) => v !== null)),
        // bfi's llama-bench-method tg: a fixed N-forward loop, so a short engine-path tg run still has it.
        tg128_lb: stats(rows.map((r) => r.tg_lb).filter((v) => v !== null && v !== undefined)),
        short_tg_runs: all.filter((s) => s.short_tg).length,
        failed_runs: all.filter((s) => s.failed).length,
        flagged_loaded_runs: all.filter((s) => !s.failed && s.flagged_loaded).length,
        mean_pre_load_pct: pre.length ? Math.round((10 * pre.reduce((s, x) => s + x, 0)) / pre.length) / 10 : null,
        max_during_load_pct: during.length ? Math.max(...during) : null,
      };
    }
  }
  const verdicts = [];
  for (const m of models) {
    for (const [x, y] of pairs) {
      for (const metric of ['pp512', 'tg128']) {
        verdicts.push({ model: m, x, y, metric, verdict: verdict(cells[m][x]?.[metric], cells[m][y]?.[metric], minSamples) });
      }
      // Like-for-like tg: a side that has the llama-bench-method reading uses it, the other side's
      // tg128 already is that method (llama-bench). Only when one side has it; both tg128 verdicts stay.
      const cx = cells[m][x];
      const cy = cells[m][y];
      if (cx && cy && (cx.tg128_lb.n || cy.tg128_lb.n)) {
        const pick = (c) => (c.tg128_lb.n ? c.tg128_lb : c.tg128);
        verdicts.push({ model: m, x, y, metric: 'tg128_lb', verdict: verdict(pick(cx), pick(cy), minSamples) });
      }
    }
  }
  return { meta, engines, models, cells, verdicts, samples };
}

/// Verdict-table labels. tg128 stays bfi's engine path (sampling included); tg128_lb is the like-for-like one.
export const METRIC_LABELS = {
  tg128: 'tg128 (bfi engine path incl. sampling)',
  tg128_lb: 'tg128_lb (like-for-like: llama-bench method)',
};

const f2 = (v) => (Number.isFinite(v) ? v.toFixed(2) : 'n/a');

export function toMarkdown(r) {
  const L = [];
  L.push('# Engine benchmark (generated)', '');
  L.push('## Run metadata', '');
  for (const [k, v] of Object.entries(r.meta)) L.push(`- **${k}**: ${String(v).replace(/\n/g, ' / ')}`);
  L.push('', 'Units: tokens/s. Cell = median (min-max), cv = sample standard deviation / mean.', '');
  for (const m of r.models) {
    L.push(`## ${m}`, '', '| Engine | n | pp512 median (min-max) | pp cv % | tg128 median (min-max) | tg cv % | pre-run load % | max other load during % | failed | excluded loaded |', '|---|---|---|---|---|---|---|---|---|---|');
    for (const e of r.engines) {
      const c = r.cells[m][e];
      L.push(
        `| ${e} | ${c.pp512.n}/${c.tg128.n} | ${f2(c.pp512.median)} (${f2(c.pp512.min)}-${f2(c.pp512.max)}) | ${f2(c.pp512.cv_pct)} | ${f2(c.tg128.median)} (${f2(c.tg128.min)}-${f2(c.tg128.max)}) | ${f2(c.tg128.cv_pct)} | ${c.mean_pre_load_pct ?? 'n/a'} | ${c.max_during_load_pct ?? 'n/a'} | ${c.failed_runs}${c.short_tg_runs ? ` (+${c.short_tg_runs} short tg)` : ''} | ${c.flagged_loaded_runs} |`,
      );
    }
    if (r.engines.some((e) => r.cells[m][e].tg128_lb?.n)) {
      L.push('', '| Engine | n | tg128_lb median (min-max) | tg128_lb cv % |', '|---|---|---|---|');
      for (const e of r.engines) {
        const c = r.cells[m][e].tg128_lb;
        if (c?.n) L.push(`| ${e} | ${c.n} | ${f2(c.median)} (${f2(c.min)}-${f2(c.max)}) | ${f2(c.cv_pct)} |`);
      }
      L.push('', 'tg128_lb = bfi tg timed the llama-bench way: N one-token forwards from an empty cache, no sampling (row `tg128 (llama-bench method)`).');
    }
    L.push('', '| X vs Y | metric | verdict (X relative to Y) |', '|---|---|---|');
    for (const v of r.verdicts.filter((q) => q.model === m)) L.push(`| ${v.x} vs ${v.y} | ${METRIC_LABELS[v.metric] ?? v.metric} | ${v.verdict} |`);
    L.push('');
  }
  L.push(
    'Verdict bar: "faster" only if min(X) > max(Y); "slower" only if max(X) < min(Y); otherwise "within spread". ' +
      `"insufficient samples" when either cell has fewer than ${r.meta.min_samples ?? NO_MIN_SAMPLES} clean samples. ` +
      'Failed runs (non-zero exit, no row) and runs still loaded after their retries are excluded; a bfi tg run that stopped short of tg128 is not redone for being short (only for load or failure) and only its tg is excluded. ' +
      'Load columns cover every attempt, excluded ones included.',
    '',
  );
  return L.join('\n');
}

async function main() {
  const o = parseArgs(process.argv.slice(2));
  const engines = Object.fromEntries(o.engine.map(kv));
  const models = Object.fromEntries(o.model.map(kv));
  const names = Object.keys(engines);
  const modelNames = Object.keys(models);
  const pairs = o.pair.map((p) => p.split(':'));
  if (!names.length || !modelNames.length || !o.threads) throw new Error('need --engine, --model and --threads');
  mkdirSync(o.out, { recursive: true });
  const meta = {};
  for (const m of o.meta) {
    const [k, v] = kv(m);
    meta[k] = v;
  }
  meta.threads = o.threads;
  meta.rounds = o.rounds;
  meta.pp = PP;
  meta.tg = TG;
  meta.min_samples = DEFAULT_MIN_SAMPLES;
  if (o.rounds < DEFAULT_MIN_SAMPLES) console.warn(`--rounds ${o.rounds} is below ${DEFAULT_MIN_SAMPLES}: every verdict will be "insufficient samples"`);
  meta.loadavg_start = loadavg();
  meta.busy_pct_start = await machineBusyPct();
  meta.started = new Date().toISOString();
  try {
    meta.lscpu = execFileSync('lscpu', { encoding: 'utf8' }).split('\n').filter((l) => /Model name|^CPU\(s\)|Thread|Core|Socket|Flags|Architecture/.test(l)).map((l) => l.trim()).join(' | ');
  } catch {
    meta.lscpu = `${process.arch}; ${cpus().length} x ${cpus()[0]?.model.trim() ?? 'unknown'}`;
  }

  const samples = [];
  for (let round = 1; round <= o.rounds; round++) {
    const order = roundOrder(names, round);
    for (const model of modelNames) {
      for (const engine of order) {
        let rec = null;
        const tries = [];
        for (let attempt = 1; ; attempt++) {
          const pre = await machineBusyPct();
          const run = await runOnce(engine, engines[engine], models[model], o.threads);
          const post = await machineBusyPct(1000);
          const parsed = parseBenchOutput(run.out);
          const during = run.during_load_pct;
          const outcome = classifyRun(run.code, parsed, [pre, during, post]);
          tries.push({ pre, during, post });
          rec = { round, model, engine, attempt, ...parsed, seconds: run.seconds, pre_load_pct: pre, during_load_pct: during, post_load_pct: post, failed: outcome.failed, short_tg: outcome.short, flagged_loaded: outcome.loaded, exit: run.code, tries };
          if (outcome.failed) rec.stderr_tail = run.err.slice(-400);
          console.log(`${engine} ${model} r${round} a${attempt}: pp=${parsed.pp} tg=${parsed.tg}${parsed.tg_lb !== undefined ? ` tg_lb=${parsed.tg_lb}` : ''} pre=${pre} during=${during} post=${post}${outcome.failed ? ' FAILED' : ''}${outcome.short ? ` SHORT(${parsed.tg_generated})` : ''}${outcome.loaded ? ' LOADED' : ''}`);
          if (!shouldRetry(outcome, attempt)) break;
        }
        samples.push(rec);
      }
    }
  }
  meta.loadavg_end = loadavg();
  meta.busy_pct_end = await machineBusyPct();
  meta.finished = new Date().toISOString();
  const report = buildReport(meta, names, modelNames, samples, pairs, { minSamples: DEFAULT_MIN_SAMPLES });
  writeFileSync(join(o.out, 'results.json'), JSON.stringify(report, null, 2));
  writeFileSync(join(o.out, 'results.md'), toMarkdown(report));
  console.log(toMarkdown(report));
}

if (import.meta.url === `file://${process.argv[1]}` || process.argv[1]?.endsWith('engines-bench.mjs')) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}
