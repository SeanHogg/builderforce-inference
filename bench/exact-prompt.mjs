// CI supplement for 194ced52. Measure equal prompt lengths with each CLI's own synthetic input.
import assert from 'node:assert/strict';
import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  DEFAULT_MIN_SAMPLES, LOAD_LIMIT_PCT, kv, machineBusyPct, roundOrder,
  runWithLoad, shouldRetry, stats, verdict,
} from './engines-bench.mjs';
import { lengthCommand, parseLengthArgs, parseLengthRun } from './prefill-lengths.mjs';

export function exactCommand(engine, exe, model, threads) {
  // With these five tokenizers, bfi's synthetic prompt has one extra token. Verify it below.
  return lengthCommand(engine, exe, model, engine === 'bfi' ? 511 : 512, threads);
}

export function exactSample(engine, run, pre, post) {
  const loaded = [pre, run.during_load_pct, post].some(p => p > LOAD_LIMIT_PCT);
  let pp = null;
  if (run.code === 0) {
    if (engine === 'bfi') {
      const metrics = JSON.parse(run.out);
      assert.equal(metrics.ppPromptTokens, 512, 'expected bfi ppPromptTokens === 512');
      pp = metrics.ppTokensPerSec;
    } else {
      const rows = [...run.out.matchAll(/\|\s*pp(\d+)\s*\|/g)];
      assert.deepEqual(rows.map(m => m[1]), ['512'], 'expected one pp512 row');
      pp = parseLengthRun(run.out.slice(rows[0].index), '', 512).pp;
    }
  }
  if (!Number.isFinite(pp) || pp <= 0) pp = null;
  return { pp, ppPromptTokens: pp === null ? null : 512, failed: pp === null, loaded };
}

export function report(samples, models, engines, threads) {
  const lines = [
    `# 512 prompt tokens, ${threads} threads`, '',
    'Each engine uses its own synthetic input. Rates are prompt tokens/s over clean rounds.',
    'A comparison requires three clean rounds per engine and separate ranges for a speed claim.', '',
    '| Model | Engine | Clean | Failed | Loaded only | Median (min–max) | bfi vs engine |',
    '|---|---|---:|---:|---:|---:|---|',
  ];
  for (const model of models) {
    const rows = engine => samples.filter(s => s.model === model && s.engine === engine);
    const clean = engine => stats(rows(engine).filter(s => !s.failed && !s.loaded).map(s => s.pp));
    for (const engine of engines) {
      const s = clean(engine);
      const failed = rows(engine).filter(r => r.failed).length;
      const loaded = rows(engine).length - failed - s.n;
      const rate = s.n ? `${s.median.toFixed(2)} (${s.min.toFixed(2)}–${s.max.toFixed(2)})` : '—';
      const result = engine === 'bfi' ? '—' : verdict(clean('bfi'), s, DEFAULT_MIN_SAMPLES);
      lines.push(`| ${model} | ${engine} | ${s.n} | ${failed} | ${loaded} | ${rate} | ${result} |`);
    }
  }
  return lines.join('\n') + '\n';
}

async function main() {
  const { engine, model, lengths, rounds, threads, out } = parseLengthArgs(process.argv.slice(2));
  assert.deepEqual(lengths, [512]);
  assert.equal(rounds, 7);
  assert.ok(Number.isInteger(threads) && threads > 0);
  const engines = Object.fromEntries(engine.map(kv));
  const models = Object.fromEntries(model.map(kv));
  const names = Object.keys(engines);
  assert.deepEqual(names, ['llamacpp_prebuilt', 'bfi', 'llamacpp_source', 'ik_llama']);
  assert.equal(Object.keys(models).length, 5);
  mkdirSync(out, { recursive: true });
  const log = join(out, 'attempts.jsonl');
  writeFileSync(log, '');
  const samples = [];
  for (let round = 1; round <= rounds; round++) {
    for (const [model, gguf] of Object.entries(models)) {
      for (const engine of roundOrder(names, round)) {
        const [exe, ...args] = exactCommand(engine, engines[engine], gguf, threads);
        const env = engine === 'bfi' ? { ...process.env, BFI_THREADS: String(threads) } : process.env;
        for (let attempt = 1; ; attempt++) {
          const id = { round, model, engine, attempt, threads };
          const pre = await machineBusyPct();
          const run = await runWithLoad(exe, args, env);
          const post = await machineBusyPct(1000);
          // Preserve raw evidence before checking the count, even on a loaded attempt.
          appendFileSync(log, JSON.stringify({ ...id, exe, pre, post, ...run }) + '\n');
          const sample = { ...id, pre, during: run.during_load_pct, post, ...exactSample(engine, run, pre, post) };
          console.log(JSON.stringify(sample));
          if (shouldRetry(sample, attempt)) continue;
          samples.push(sample);
          break;
        }
      }
    }
  }
  writeFileSync(join(out, 'results.json'), JSON.stringify(samples, null, 2));
  writeFileSync(join(out, 'results.md'), report(samples, Object.keys(models), names, threads));
  for (const model of Object.keys(models)) {
    for (const engine of names) {
      assert.ok(samples.some(s => s.model === model && s.engine === engine && !s.failed), `No valid output from ${engine} for ${model}`);
    }
  }
}

if (process.argv[1]?.endsWith('exact-prompt.mjs')) await main();
