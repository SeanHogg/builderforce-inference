#!/usr/bin/env node
// Decides between two bfi builds run in the same rounds on one host, by the rule written down before the
// run (docs/bench/amx-prefill-rule.md). A cell is one model at one prompt length, or its tg128; a pair is
// the two builds' values from the same round. A failed run, or one on a loaded machine, gives no pair.
//
// Usage:
//   node bench/paired-rule.mjs --lengths bench-out/lengths.json --decode bench-out/results.json \
//     --next bfi_amx --base bfi_off --out bench-out/rule.md
import { readFileSync, writeFileSync } from 'node:fs';
import { median } from './engines-bench.mjs';

export const ROUNDS = 10; // pairs a cell needs before the change can land
export const WINS = 9; // rounds that must agree on the direction
export const MIN_GAIN = 0.03; // median gain of every TARGET cell
export const MAX_LOSS = 0.02; // median loss that no cell may exceed
export const TARGET = 'pp512';

/// `{ round, model, engine, cell, value }` of prefill-lengths' rows and engines-bench's samples (tg128 as
/// llama-bench times it); `value` is null for a run that does not count.
export function readRuns(lengths, decode) {
  const pp = lengths.map((r) => ({ round: r.round, model: r.model, engine: r.engine, cell: `pp${r.n}`, value: r.pp ?? null }));
  const tg = decode.samples.map((s) => ({
    round: s.round,
    model: s.model,
    engine: s.engine,
    cell: 'tg128',
    value: s.failed || s.flagged_loaded ? null : (s.tg_lb ?? null),
  }));
  return [...pp, ...tg];
}

/// One entry per model and cell that either build ran: the pairs, the rounds `next` won and lost, and the
/// median of its per-round change (null without a pair).
export function pairCells(runs, next, base) {
  const cells = new Map();
  for (const r of runs) {
    if (r.engine !== next && r.engine !== base) continue;
    const key = `${r.model} ${r.cell}`;
    if (!cells.has(key)) cells.set(key, { model: r.model, cell: r.cell, rounds: new Map() });
    const { rounds } = cells.get(key);
    rounds.set(r.round, { ...rounds.get(r.round), [r.engine]: r.value });
  }
  return [...cells.values()].map(({ model, cell, rounds }) => {
    const pairs = [...rounds.values()].filter((p) => p[next] && p[base]);
    const changes = pairs.map((p) => p[next] / p[base] - 1);
    return {
      model,
      cell,
      pairs: pairs.length,
      wins: changes.filter((c) => c > 0).length,
      losses: changes.filter((c) => c < 0).length,
      change: changes.length ? median(changes) : null,
    };
  });
}

export const gains = (c) => c.wins >= WINS && c.change >= MIN_GAIN;
export const loses = (c) => c.losses >= WINS && c.change < -MAX_LOSS;

/// 'lost' when any cell loses; 'lands' when all `expected` cells ({ model, cell }) have every pair and
/// each model's TARGET gains; else 'undecided'.
export function decide(cells, expected) {
  if (cells.some(loses)) return 'lost';
  const found = expected.map((e) => cells.find((c) => c.model === e.model && c.cell === e.cell));
  const complete = found.every((c) => c && c.pairs >= ROUNDS);
  const targets = found.filter((c) => c?.cell === TARGET);
  return complete && targets.length > 0 && targets.every(gains) ? 'lands' : 'undecided';
}

export function toMarkdown(cells, verdict, next, base) {
  const rows = cells.map((c) => {
    const change = c.change === null ? 'unmeasured' : `${c.change >= 0 ? '+' : ''}${(100 * c.change).toFixed(1)} %`;
    const status = loses(c) ? 'loses' : gains(c) ? 'gains' : 'neither';
    return `| ${c.model} | ${c.cell} | ${c.pairs} | ${c.wins} | ${c.losses} | ${change} | ${status} |`;
  });
  return [
    `# ${next} against ${base}: ${verdict}`,
    '',
    '| Model | Cell | Pairs | Rounds faster | Rounds slower | Median change | Rule |',
    '|---|---|---|---|---|---|---|',
    ...rows,
    '',
  ].join('\n');
}

/// The cells the rule names: every length and tg128, for each model.
export const expectedCells = (models, lengths) => models.flatMap((model) => [...lengths.map((n) => `pp${n}`), 'tg128'].map((cell) => ({ model, cell })));

/// The files and lengths of the rule. Fixed here, so a run that leaves one out cannot land.
export const RULE_MODELS = ['Qwen3-0.6B-Q4_K_M', 'Qwen3-0.6B-Q8_0'];
export const RULE_LENGTHS = [4, 8, 16, 17, 32, 64, 96, 127, 128, 129, 256, 512];

function main(argv) {
  const o = {};
  for (let i = 0; i < argv.length; i += 2) o[argv[i].replace(/^--/, '')] = argv[i + 1];
  for (const k of ['lengths', 'decode', 'next', 'base', 'out']) if (!o[k]) throw new Error(`missing --${k}`);
  const json = (path) => JSON.parse(readFileSync(path, 'utf8'));
  const cells = pairCells(readRuns(json(o.lengths), json(o.decode)), o.next, o.base);
  const md = toMarkdown(cells, decide(cells, expectedCells(RULE_MODELS, RULE_LENGTHS)), o.next, o.base);
  writeFileSync(o.out, md);
  console.log(md);
}

if (process.argv[1]?.endsWith('paired-rule.mjs')) main(process.argv.slice(2));
