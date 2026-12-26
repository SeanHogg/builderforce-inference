// The decision of bench/paired-run.mjs, by the rule written down before the run
// (docs/bench/amx-prefill-rule.md). A cell is one model at one prompt length, or its tg128. Two builds
// are compared round by round. Every round counts as measured: none is redone or dropped, and a file
// that does not hold rounds 1 to ROUNDS of every cell exactly once is an error, not a result.
import { median } from './engines-bench.mjs';

export const ROUNDS = 10;
export const WINS = 9; // rounds that must agree on the direction
export const MIN_GAIN = 0.03; // median gain of every TARGET cell
export const MAX_LOSS = 0.02; // median loss that no cell may exceed
export const TARGET = 'pp512';

/// The builds: AMX on, the same binary with BFI_AMX=0, main before the change; and the two rivals.
export const [ON, OFF, BASE] = ['bfi_amx', 'bfi_off', 'bfi_base'];
export const ENGINES = [ON, OFF, BASE, 'llamacpp', 'ik_llama'];
export const MODELS = ['Qwen3-0.6B-Q4_K_M', 'Qwen3-0.6B-Q8_0'];
export const CELLS = [...[4, 8, 16, 17, 32, 64, 96, 127, 128, 129, 256, 512].map((n) => `pp${n}`), 'tg128'];
/// `prefill groups` as `bfi bench` reports them with the AMX kernels chosen.
export const AMX_GROUPS = 'amx-int8';
export const OFF_GROUPS = 'avx512-vnni';

const measured = (r) => Number.isFinite(r.value) && r.value > 0;
const where = (r) => `${r.engine} ${r.model} ${r.cell} round ${r.round}`;

/// Why this run ends the whole bench, or null. The AMX build failing loses. Anything else failing, or a
/// build that did not run the kernels it stands for, makes the bench invalid.
export function endsBench(r) {
  if (!measured(r)) return { verdict: r.engine === ON ? 'lost' : 'invalid', reason: `${where(r)} failed: ${r.error ?? 'no value'}` };
  if (r.engine === ON && r.groups !== AMX_GROUPS) return { verdict: 'invalid', reason: `${where(r)}: AMX is not active (${r.groups})` };
  if (r.engine === OFF && r.groups !== OFF_GROUPS) return { verdict: 'invalid', reason: `${where(r)}: not on ${OFF_GROUPS} (${r.groups})` };
  return null;
}

/// The runs of the rule that `runs` do not hold. Throws on one that is there twice or not in the rule.
export function missing(runs) {
  const left = new Set(ENGINES.flatMap((engine) => MODELS.flatMap((model) => CELLS.flatMap((cell) => Array.from({ length: ROUNDS }, (_, i) => where({ engine, model, cell, round: i + 1 }))))));
  for (const r of runs) if (!left.delete(where(r))) throw new Error(`${where(r)} is there twice or not in the rule`);
  return [...left];
}

/// Per model and cell with all its rounds, `next` against `base`: rounds won and lost and the median of the
/// per-round change.
export function pairCells(runs, next, base) {
  const value = new Map(runs.map((r) => [where(r), r.value]));
  return MODELS.flatMap((model) =>
    CELLS.map((cell) => {
      const at = (engine, i) => value.get(where({ engine, model, cell, round: i + 1 }));
      const changes = Array.from({ length: ROUNDS }, (_, i) => (at(next, i) && at(base, i) ? at(next, i) / at(base, i) - 1 : NaN));
      return { model, cell, wins: changes.filter((c) => c > 0).length, losses: changes.filter((c) => c < 0).length, change: changes.some(Number.isNaN) ? NaN : median(changes) };
    }),
  ).filter((c) => Number.isFinite(c.change));
}

export const gains = (c) => c.wins >= WINS && c.change >= MIN_GAIN;
export const loses = (c) => c.losses >= WINS && c.change < -MAX_LOSS;

/// Why these runs have lost, however the bench ended, or null: the AMX build failed, or a cell with all
/// its rounds loses, AMX on against off or off against the base.
function lost(runs) {
  const failed = runs.map(endsBench).find((e) => e?.verdict === 'lost');
  if (failed) return failed;
  for (const [next, base] of [[ON, OFF], [OFF, BASE]]) {
    const c = pairCells(runs, next, base).find(loses);
    if (c) return { verdict: 'lost', reason: `${next} is slower than ${base} at ${c.model} ${c.cell}: ${c.losses} rounds, median ${percent(c.change)}` };
  }
  return null;
}

/// `{ verdict, reason }`: 'lands', 'lost', 'undecided', 'invalid', or 'none' for a bench cut short that has
/// not lost.
export function decide(runs) {
  const left = missing(runs);
  const end = lost(runs) ?? runs.map(endsBench).find(Boolean);
  if (end) return end;
  if (left.length) return { verdict: 'none', reason: `${left.length} runs are missing, the first: ${left[0]}` };
  const targets = pairCells(runs, ON, OFF).filter((c) => c.cell === TARGET);
  return targets.every(gains) ? { verdict: 'lands', reason: `${TARGET} gains for every file and no cell loses` } : { verdict: 'undecided', reason: `no cell loses, and ${TARGET} does not gain for every file` };
}

export const percent = (c) => `${c >= 0 ? '+' : ''}${(100 * c).toFixed(1)} %`;
