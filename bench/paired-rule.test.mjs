// Run: node --test bench/paired-rule.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { decide, expectedCells, pairCells, readRuns, RULE_LENGTHS, RULE_MODELS, toMarkdown } from './paired-rule.mjs';

/// Ten rounds of one cell: base 100, next 100 * (1 + change) per round.
const cell = (model, name, changes) =>
  changes.flatMap((c, i) => [
    { round: i + 1, model, engine: 'off', cell: name, value: 100 },
    { round: i + 1, model, engine: 'on', cell: name, value: c === null ? null : 100 * (1 + c) },
  ]);
const all = (c) => Array(10).fill(c);
const EXPECTED = expectedCells(['m'], [8, 512]);
const verdict = (pp8, pp512, tg) => decide(pairCells([...cell('m', 'pp8', pp8), ...cell('m', 'pp512', pp512), ...cell('m', 'tg128', tg)], 'on', 'off'), EXPECTED);

test('nine rounds and a 3 % median land it; eight rounds or a smaller median do not', () => {
  assert.equal(verdict(all(0), [...Array(9).fill(0.05), -0.2], all(0)), 'lands');
  assert.equal(verdict(all(0), [...Array(8).fill(0.05), -0.2, -0.2], all(0)), 'undecided');
  assert.equal(verdict(all(0), all(0.029), all(0)), 'undecided');
});

test('a loss needs both nine rounds and a median over 2 %, in any cell', () => {
  assert.equal(verdict([...Array(9).fill(-0.05), 0.1], all(0.1), all(0)), 'lost');
  assert.equal(verdict(all(0), all(0.1), all(-0.03)), 'lost');
  assert.equal(verdict(all(-0.015), all(0.1), all(0)), 'lands');
  assert.equal(verdict([...Array(8).fill(-0.05), 0.1, 0.1], all(0.1), all(0)), 'lands');
});

test('every file needs its own pp512 gain, and a missing round or cell cannot land', () => {
  const two = expectedCells(['a', 'b'], [512]);
  const runs = (b) => ['a', 'b'].flatMap((m) => [...cell(m, 'pp512', all(m === 'a' ? 0.1 : b)), ...cell(m, 'tg128', all(0))]);
  assert.equal(decide(pairCells(runs(0.1), 'on', 'off'), two), 'lands');
  assert.equal(decide(pairCells(runs(0.01), 'on', 'off'), two), 'undecided');
  assert.equal(verdict([null, ...Array(9).fill(0)], all(0.1), all(0)), 'undecided');
  assert.equal(decide(pairCells(cell('m', 'pp512', all(0.1)), 'on', 'off'), EXPECTED), 'undecided');
  assert.equal(decide([], []), 'undecided');
});

test('pairs are by round, not by order, and other engines are ignored', () => {
  const runs = [
    { round: 1, model: 'm', engine: 'on', cell: 'pp8', value: 110 },
    { round: 2, model: 'm', engine: 'off', cell: 'pp8', value: 200 },
    { round: 2, model: 'm', engine: 'on', cell: 'pp8', value: 180 },
    { round: 1, model: 'm', engine: 'off', cell: 'pp8', value: 100 },
    { round: 1, model: 'm', engine: 'ik', cell: 'pp8', value: 900 },
  ];
  const [c] = pairCells(runs, 'on', 'off');
  assert.deepEqual([c.pairs, c.wins, c.losses], [2, 1, 1]);
  assert.ok(Math.abs(c.change) < 1e-9);
});

test('failed and loaded runs have no value, and tg128 is the llama-bench method', () => {
  const sample = { round: 1, model: 'm', engine: 'on', tg: 50, tg_lb: 60, failed: false, flagged_loaded: false };
  const runs = readRuns([{ round: 1, model: 'm', n: 8, engine: 'on', pp: 5 }, { round: 2, model: 'm', n: 8, engine: 'on', pp: null }], {
    samples: [sample, { ...sample, failed: true }, { ...sample, flagged_loaded: true }],
  });
  assert.deepEqual(runs.map((r) => [r.cell, r.value]), [['pp8', 5], ['pp8', null], ['tg128', 60], ['tg128', null], ['tg128', null]]);
});

test('the rule names two files with twelve lengths and tg128 each, and the report states the verdict', () => {
  assert.equal(expectedCells(RULE_MODELS, RULE_LENGTHS).length, 26);
  const cells = pairCells(cell('m', 'pp512', all(0.05)), 'on', 'off');
  const md = toMarkdown(cells, 'undecided', 'on', 'off');
  assert.match(md, /^# on against off: undecided/);
  assert.match(md, /\| m \| pp512 \| 10 \| 10 \| 0 \| \+5\.0 % \| gains \|/);
});
