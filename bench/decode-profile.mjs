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
//     --exe /p/target/release/examples/decode_profile \
//     --model Qwen3-0.6B-Q4_K_M=/m/a.gguf --model Qwen3-0.6B-Q8_0=/m/b.gguf
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { LOAD_LIMIT_PCT, kv, loadavg, machineBusyPct, roundOrder, shouldRetry, spawnCapture } from './engines-bench.mjs';

export const DECODE_TOKENS = 64;

/// `--exe <path> --model name=path... --threads N --rounds N --out dir`; any other option is an error.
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
    else if (key === 'exe' || key === 'out') o[key] = v;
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

async function main() {
  const o = parseProfileArgs(process.argv.slice(2));
  const models = Object.fromEntries(o.model.map(kv));
  const modelNames = Object.keys(models);
  if (!o.exe || !modelNames.length || !o.threads) throw new Error('need --exe, --model and --threads');
  mkdirSync(o.out, { recursive: true });
  const index = [`# Decode profile (decode_profile, ${DECODE_TOKENS} decodes, ${o.threads} threads)`, '', `loadavg start ${loadavg()}`, ''];
  for (let round = 1; round <= o.rounds; round++) {
    for (const model of roundOrder(modelNames, round)) {
      for (let attempt = 1; ; attempt++) {
        const pre = await machineBusyPct();
        const run = await spawnCapture(o.exe, [models[model], String(DECODE_TOKENS)], { ...process.env, BFI_THREADS: String(o.threads) });
        const post = await machineBusyPct(1000);
        const outcome = classifyProfileRun(run.code, [pre, post]);
        const header = runHeader({ model, round, attempt, threads: o.threads, pre, post, code: run.code, loaded: outcome.loaded });
        const file = `${model}-r${round}.txt`;
        writeFileSync(join(o.out, file), header + run.out + (run.err ? `\n--- stderr ---\n${run.err}` : ''));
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
