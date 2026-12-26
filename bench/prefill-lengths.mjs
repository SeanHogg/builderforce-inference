#!/usr/bin/env node
// Prompt processing at several prompt lengths, with peak memory and load time, for the engines of
// bench/engines-bench.mjs on the same runner and threads. The per-call costs of a prefill (weight
// repack, buffers) are fixed, so their share falls with the prompt: one length does not show them.
//
// Every run is its own process under `/usr/bin/time -f 'peak_kb %M'` (Linux): a `bfi*` engine as
// `bfi bench <gguf> --pp N --tg 1 --metrics-json` (its pp, load ms and resident bytes), any other
// as `llama-bench -p N -n 0 -r 1` (its pp; no load time in that output, so "unmeasured").
// Rounds are interleaved and the engine order alternates (engines-bench's roundOrder).
//
// Usage:
//   node bench/prefill-lengths.mjs --out bench-out --threads 2 --rounds 5 --lengths 128,512,2048 \
//     --engine bfi_a=/p/bfi --engine llamacpp=/p/llama-bench --model Qwen3-0.6B-Q8_0=/m/b.gguf
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { kv, roundOrder, spawnCapture, stats } from './engines-bench.mjs';

/// The options above; any other is an error.
export function parseLengthArgs(argv) {
  const o = { engine: [], model: [], lengths: [128, 512, 2048], rounds: 5, threads: 0, out: 'bench-out' };
  for (let i = 0; i < argv.length; i += 2) {
    const key = argv[i].replace(/^--/, '');
    const v = argv[i + 1];
    if (!argv[i].startsWith('--') || !(key in o)) throw new Error(`unknown option ${argv[i]}`);
    if (v === undefined) throw new Error(`missing value for ${argv[i]}`);
    if (Array.isArray(o[key]) && key !== 'lengths') o[key].push(v);
    else if (key === 'lengths') o.lengths = v.split(',').map(Number);
    else o[key] = key === 'out' ? v : Number(v);
  }
  return o;
}

/// The command after `/usr/bin/time` for one run of engine `name`.
export function lengthCommand(name, exe, gguf, n, threads) {
  return name.startsWith('bfi')
    ? [exe, 'bench', gguf, '--pp', String(n), '--tg', '1', '--metrics-json']
    : [exe, '-m', gguf, '-p', String(n), '-n', '0', '-t', String(threads), '-r', '1'];
}

/// `{ pp, peak_mb, load_ms, resident_mb }` of a run's output; a figure the engine does not print is null.
export function parseLengthRun(out, err, n) {
  const peak = err.match(/^prompt_peak_kb (\d+)$/m);
  const row = out.match(new RegExp(`\\|\\s*pp${n}\\s*\\|\\s*([\\d.]+)`));
  const line = out.split('\n').find((l) => l.startsWith('{'));
  const json = line ? JSON.parse(line) : {};
  const pp = json.ppTokensPerSec ?? (row ? Number(row[1]) : null);
  return {
    pp,
    peak_mb: peak ? Number(peak[1]) / 1024 : null,
    load_ms: json.loadMs ?? null,
    resident_mb: json.residentBytes ? json.residentBytes / 2 ** 20 : null,
  };
}

const cell = (xs, digits) => {
  const v = xs.filter((x) => x !== null);
  if (!v.length) return 'unmeasured';
  const s = stats(v);
  return `${s.median.toFixed(digits)} (${s.min.toFixed(digits)}-${s.max.toFixed(digits)})`;
};

/// One table per model: a row per length and engine, `median (min-max)` over the runs.
export function lengthReport(rows, lengths, engines, models) {
  const L = ['# Prompt processing by prompt length, median (min-max)', ''];
  for (const m of models) {
    L.push(`## ${m}`, '', '| Prompt tokens | Engine | n | pp tok/s | peak RSS MB | load ms | retained MB |', '|---|---|---|---|---|---|---|');
    for (const n of lengths) {
      for (const e of engines) {
        const r = rows.filter((x) => x.model === m && x.n === n && x.engine === e && x.pp !== null);
        const col = (k, d) => cell(r.map((x) => x[k]), d);
        L.push(`| ${n} | ${e} | ${r.length} | ${col('pp', 1)} | ${col('peak_mb', 0)} | ${col('load_ms', 0)} | ${col('resident_mb', 0)} |`);
      }
    }
    L.push('');
  }
  return L.join('\n');
}

async function main() {
  const o = parseLengthArgs(process.argv.slice(2));
  const [engines, models] = [Object.fromEntries(o.engine.map(kv)), Object.fromEntries(o.model.map(kv))];
  mkdirSync(o.out, { recursive: true });
  const rows = [];
  for (let round = 1; round <= o.rounds; round++) {
    for (const [model, gguf] of Object.entries(models)) {
      for (const n of o.lengths) {
        for (const engine of roundOrder(Object.keys(engines), round)) {
          const env = engine.startsWith('bfi') ? { ...process.env, BFI_THREADS: String(o.threads) } : process.env;
          const run = await spawnCapture('/usr/bin/time', ['-f', 'peak_kb %M', ...lengthCommand(engine, engines[engine], gguf, n, o.threads)], env);
          const got = run.code === 0 ? parseLengthRun(run.out, run.err, n) : { pp: null };
          rows.push({ round, model, n, engine, ...got });
          console.log(`${engine} ${model} n=${n} r${round}: ${JSON.stringify(got)}${got.pp === null ? ` FAILED ${run.err.slice(-300)}` : ''}`);
        }
      }
    }
  }
  const md = lengthReport(rows, o.lengths, Object.keys(engines), Object.keys(models));
  writeFileSync(join(o.out, 'lengths.json'), JSON.stringify(rows, null, 1));
  writeFileSync(join(o.out, 'lengths.md'), md);
  console.log(md);
}

if (process.argv[1]?.endsWith('prefill-lengths.mjs')) await main();
