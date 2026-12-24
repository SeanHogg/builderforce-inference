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
// Usage:
//   node bench/decode-profile.mjs --out profile-out --threads 4 --rounds 3 \
//     --engine decode_profile=/p/target/release/examples/decode_profile \
//     --model Qwen3-0.6B-Q4_K_M=/m/a.gguf --model Qwen3-0.6B-Q8_0=/m/b.gguf
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { LOAD_LIMIT_PCT, kv, loadavg, machineBusyPct, parseArgs, roundOrder, shouldRetry } from './engines-bench.mjs';

export const DECODE_TOKENS = 64;
const RUN_TIMEOUT_MS = 15 * 60 * 1000;

/// One run's outcome in the shape shouldRetry takes: failed (exit), loaded (other load above the limit).
export function classifyProfileRun(code, loadPcts) {
  return { failed: code !== 0, loaded: loadPcts.some((p) => (p ?? 0) > LOAD_LIMIT_PCT) };
}

/// The header written above a run's raw output.
export function runHeader({ model, round, attempt, threads, pre, post, code, loaded }) {
  return `# ${model} round ${round} attempt ${attempt}: threads ${threads}, decode ${DECODE_TOKENS}, exit ${code}, other load before ${pre ?? 'n/a'}% after ${post ?? 'n/a'}%${loaded ? ', LOADED' : ''}\n\n`;
}

function runOnce(exe, gguf, threads) {
  return new Promise((resolve) => {
    const p = spawn(exe, [gguf, String(DECODE_TOKENS)], { env: { ...process.env, BFI_THREADS: String(threads) } });
    let out = '';
    let err = '';
    p.stdout.on('data', (d) => (out += d));
    p.stderr.on('data', (d) => (err += d));
    const timer = setTimeout(() => p.kill('SIGKILL'), RUN_TIMEOUT_MS);
    const done = (code, extra = '') => {
      clearTimeout(timer);
      resolve({ code, out: out + (err ? `\n--- stderr ---\n${err}` : '') + extra });
    };
    p.on('close', (code) => done(code));
    p.on('error', (e) => done(-1, String(e)));
  });
}

async function main() {
  const o = parseArgs(process.argv.slice(2));
  const exes = Object.values(Object.fromEntries(o.engine.map(kv)));
  const models = Object.fromEntries(o.model.map(kv));
  const modelNames = Object.keys(models);
  if (exes.length !== 1 || !modelNames.length || !o.threads) throw new Error('need one --engine, --model and --threads');
  mkdirSync(o.out, { recursive: true });
  const index = [`# Decode profile (decode_profile, ${DECODE_TOKENS} decodes, ${o.threads} threads)`, '', `loadavg start ${loadavg()}`, ''];
  for (let round = 1; round <= o.rounds; round++) {
    for (const model of roundOrder(modelNames, round)) {
      for (let attempt = 1; ; attempt++) {
        const pre = await machineBusyPct();
        const run = await runOnce(exes[0], models[model], o.threads);
        const post = await machineBusyPct(1000);
        const outcome = classifyProfileRun(run.code, [pre, post]);
        const header = runHeader({ model, round, attempt, threads: o.threads, pre, post, code: run.code, loaded: outcome.loaded });
        const file = `${model}-r${round}.txt`;
        writeFileSync(join(o.out, file), header + run.out);
        console.log(header.trim());
        if (!shouldRetry(outcome, attempt)) {
          index.push(`- ${file}: ${header.slice(2).split('\n')[0]}`);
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
