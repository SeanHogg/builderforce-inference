// Run: node --test bench/paired-draw.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { mayDraw, runIds } from './paired-draw.mjs';
import { AMX_GROUPS, CELLS, ENGINES, MODELS, OFF, OFF_GROUPS, ON, ROUNDS } from './paired-rule.mjs';

/// The first `rounds` rounds of a bench where AMX changes every cell by `change`.
const bench = (change, rounds = ROUNDS) =>
  Array.from({ length: rounds }, (_, i) =>
    MODELS.flatMap((model) =>
      CELLS.flatMap((cell) =>
        ENGINES.map((engine) => ({ round: i + 1, model, cell, engine, value: engine === ON ? 100 * (1 + change) : 100, groups: { [ON]: AMX_GROUPS, [OFF]: OFF_GROUPS }[engine] ?? null })),
      ),
    ),
  ).flat();
const ask = (started, runs, over = {}) => mayDraw({ runId: 9, attempt: 1, started, runsOf: () => runs, ...over });

test('the first draw is free to start, a re-run never is', () => {
  assert.equal(ask([], null).answer, 'draw');
  assert.equal(ask([], null, { attempt: 2 }).answer, 'refuse');
});

test('the later jobs of a run that has drawn stop, whatever it decided', () => {
  assert.equal(ask([9], bench(0)).answer, 'stop');
  assert.equal(ask([9], null).answer, 'stop', 'killed after its first timing');
  assert.equal(ask([7, 9], bench(0)).answer, 'stop');
});

test('a second draw only after an undecided one, or one without a verdict that had not lost', () => {
  assert.equal(ask([7], bench(0)).answer, 'draw');
  assert.equal(ask([7], bench(0, 4)).answer, 'draw', 'cut short');
  const broken = bench(0);
  broken.at(-1).value = null;
  assert.equal(ask([7], broken).answer, 'draw', 'a rival failed');
  assert.equal(ask([7], bench(0.1)).answer, 'refuse', 'it landed');
  assert.equal(ask([7], bench(-0.2)).answer, 'refuse', 'it lost');
  assert.equal(ask([7], bench(-0.2).slice(0, -1)).answer, 'refuse', 'cut short with cells lost');
  const crashed = bench(0, 1).slice(0, 1).map((r) => ({ ...r, value: null }));
  assert.equal(ask([7], crashed).answer, 'refuse', 'the AMX build crashed');
});

test('no third draw, and none on evidence that is not there or not readable', () => {
  assert.match(ask([7, 8], bench(0)).reason, /2 draws are used: 7, 8/);
  assert.match(ask([7], null).reason, /left no timings/);
  assert.equal(ask([7], []).answer, 'refuse');
  assert.throws(() => ask([7], [{ round: 1 }]), /not in the rule/);
  assert.throws(() => runIds([{ id: 1 }]), /without a run/);
  assert.deepEqual(runIds([{ workflow_run: { id: 7 } }, { workflow_run: { id: 7 } }]), [7]);
});
