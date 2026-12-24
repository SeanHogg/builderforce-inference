#!/usr/bin/env node
// Per-op decode profile of bfi on the same runner (and thread count) as bench/engines-bench.mjs.
//
// Runs `decode_profile <gguf> 64` (crates/bfi-models/examples/decode_profile.rs, release build)
// for every --model, `--rounds` rounds interleaved: round-major, the model order alternating per
// round (the engines bench's roundOrder). Each run's raw output is written to
// <out>/<model>-r<round>.txt behind a header with the other load measured before and after it;
// a run above the engines bench's load limit (or a failed one) is redone with its shouldRetry
// rule, and the last attempt is kept, flagged. <out>/index.md lists every run.
//
// With `--bfi <bfi binary>`, every run is followed, in the same job and with the same threads, by
// the engine path: the engines bench's own `bfi bench <gguf> --pp 512 --tg 128` (its runOnce), in
// the same output file, closed by one line comparing that tg ms/token with decode_profile's
// forward ms/token. A forward-vs-engine gap is only read from one job: two jobs are two VMs, and
// on a shared x64 host the memory bandwidth (what a decode GEMV streams) differs between them.
//
// Usage:
//   node bench/decode-profile.mjs --out profile-out --threads 4 --rounds 3 \
//     --exe /p/target/release/examples/decode_profile --bfi /p/target/release/bfi \
//     --model Qwen3-0.6B-Q4_K_M=/m/a.gguf --model Qwen3-0.6B-Q8_0=/m/b.gguf
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { LOAD_LIMIT_PCT, PP, TG, kv, loadavg, machineBusyPct, parseBenchOutput, roundOrder, runOnce, shouldRetry, spawnCapture } from './engines-bench.mjs';

export const DECODE_TOKENS = 64;

/// `--exe <path> [--bfi <path>] --model name=path... --threads N --rounds N --out dir`; any other option is an error.
export function parseProfileArgs(argv) {
  const o = { exe: '', model: [], rounds: 3, threads: 0, out: 'profile-out' };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i];
    if (!k.startsWith('--')) throw new Error(`unexpected argument ${k}`);
    const key = k.slice(2);
    const v = argv[++i];
    if (v === undefined) throw new Error(`missing value for ${k}`);
    if (key === 'model') o.model.push(v);
    else if (key === 'rounds' || key === 'threads') o[key] = Number(v);
    else if (key === 'exe' || key === 'out' || key === 'bfi') o[key] = v;
    else throw new Error(`unknown option ${k}`);
  }
  return o;
}

/// One run's outcome in the shape shouldRetry takes: failed (exit), loaded (other load above the limit).
export function classifyProfileRun(code, loadPcts) {
  return { failed: code !== 0, loaded: loadPcts.some((p) => (p ?? 0) > LOAD_LIMIT_PCT) };
}

/// The header written above a run's raw output.
export function runHeader({ model, round, attempt, threads, pre, post, code, loaded }) {
  return `# ${model} round ${round} attempt ${attempt}: threads ${threads}, decode ${DECODE_TOKENS}, exit ${code}, other load before ${pre ?? 'n/a'}% after ${post ?? 'n/a'}%${loaded ? ', LOADED' : ''}\n\n`;
}

/// decode_profile's `forward X ms/token` (the model's forward alone), or null.
export function parseForwardMs(text) {
  const m = text.match(/^forward ([\d.]+) ms\/token/m);
  return m ? Number(m[1]) : null;
}

/// The line closing a run's file: the engine path's tg ms/token (`bfi bench`, the same rate the
/// engines bench reports) against decode_profile's forward in the same job. The tg window also
/// holds the engine's greedy pick per token (decode_profile times its sampler apart).
export function engineGapLine(forwardMs, tgTokensPerSec) {
  const label = `engine path (bfi bench tg${TG})`;
  if (forwardMs === null || !(tgTokensPerSec > 0)) {
    return `${label}: no reading (forward ${forwardMs ?? 'n/a'} ms/token, tg ${tgTokensPerSec ?? 'n/a'} t/s)`;
  }
  const engineMs = 1000 / tgTokensPerSec;
  const gap = engineMs - forwardMs;
  const sign = gap >= 0 ? '+' : '-';
  const pct = (100 * Math.abs(gap)) / forwardMs;
  return `${label}: ${engineMs.toFixed(3)} ms/token vs decode_profile forward ${forwardMs.toFixed(3)} ms/token, engine - forward = ${sign}${Math.abs(gap).toFixed(3)} ms/token (${sign}${pct.toFixed(1)}% of the forward)`;
}

/// The engine-path section appended to a run's file, or '' without `--bfi` (or when the bench was
/// skipped). A short tg run (stopped before TG tokens) is no reading, as the engines bench leaves
/// its tg out.
export function engineSection(bench, forwardMs) {
  if (!bench) return '';
  const parsed = parseBenchOutput(bench.out);
  const head = `\n## engine path: bfi bench --pp ${PP} --tg ${TG} (exit ${bench.code}, other load during ${bench.during_load_pct ?? 'n/a'}%)\n\n`;
  const err = bench.err ? `\n--- stderr ---\n${bench.err}` : '';
  const line =
    parsed.tg_generated !== undefined
      ? `engine path (bfi bench tg${TG}): no reading (short tg: generated ${parsed.tg_generated} of ${TG})`
      : engineGapLine(forwardMs, parsed.tg);
  return `${head}${bench.out}${err}\n${line}\n`;
}

/// The exit code a profile pair is judged by: decode_profile's, else the bench's; a bench that
/// exited 0 without a tg row is a failure (as the engines bench's classifyRun counts it).
export function pairCode(run, bench) {
  if (run.code !== 0) return run.code;
  if (!bench) return 0;
  if (bench.code !== 0) return bench.code;
  return parseBenchOutput(bench.out).tg === null ? 1 : 0;
}

const DEFAULT_DEPS = { spawnCapture, runOnce, machineBusyPct };

/// decode_profile, then (with `--bfi`, and only when decode_profile succeeded) the engine path on
/// the same model and threads. Load is sampled before decode_profile, right after it, during the
/// bench and after the bench, so load on either run is seen. `deps` is for tests.
export async function profileOnce(o, gguf, deps = DEFAULT_DEPS) {
  const pre = await deps.machineBusyPct();
  const run = await deps.spawnCapture(o.exe, [gguf, String(DECODE_TOKENS)], { ...process.env, BFI_THREADS: String(o.threads) });
  const mid = await deps.machineBusyPct(1000);
  const bench = o.bfi && run.code === 0 ? await deps.runOnce('bfi', o.bfi, gguf, o.threads) : null;
  const post = bench ? await deps.machineBusyPct(1000) : mid;
  const code = pairCode(run, bench);
  const loads = bench ? [pre, mid, bench.during_load_pct, post] : [pre, mid];
  const outcome = classifyProfileRun(code, loads);
  return { pre, post, code, run, bench, outcome, loads };
}

async function main() {
  const o = parseProfileArgs(process.argv.slice(2));
  const models = Object.fromEntries(o.model.map(kv));
  const modelNames = Object.keys(models);
  if (!o.exe || !modelNames.length || !o.threads) throw new Error('need --exe, --model and --threads');
  mkdirSync(o.out, { recursive: true });
  const engine = o.bfi ? `, then bfi bench --pp ${PP} --tg ${TG}` : '';
  const index = [`# Decode profile (decode_profile, ${DECODE_TOKENS} decodes${engine}, ${o.threads} threads)`, '', `loadavg start ${loadavg()}`, ''];
  for (let round = 1; round <= o.rounds; round++) {
    for (const model of roundOrder(modelNames, round)) {
      for (let attempt = 1; ; attempt++) {
        const { pre, post, code, run, bench, outcome } = await profileOnce(o, models[model]);
        const header = runHeader({ model, round, attempt, threads: o.threads, pre, post, code, loaded: outcome.loaded });
        const section = engineSection(bench, parseForwardMs(run.out));
        const file = `${model}-r${round}.txt`;
        writeFileSync(join(o.out, file), header + run.out + (run.err ? `\n--- stderr ---\n${run.err}` : '') + section);
        const gap = section ? section.trimEnd().split('\n').pop() : '';
        console.log(header.trim() + (gap ? `\n${gap}` : ''));
        if (!shouldRetry(outcome, attempt)) {
          index.push(`- ${file}: ${header.slice(2).split('\n')[0]}${gap ? `; ${gap}` : ''}`);
          break;
        }
      }
    }
  }
  index.push('', `loadavg end ${loadavg()}`, '');
  writeFileSync(join(o.out, 'index.md'), index.join('\n'));
}

if (import.meta.url === `file://${process.argv[1]}` || process.argv[1]?.endsWith('decode-profile.mjs')) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}
