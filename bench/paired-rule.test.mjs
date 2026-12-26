// Run: node --test bench/paired-rule.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { AMX_GROUPS, BASE, CELLS, checkComplete, decide, ENGINES, MODELS, OFF, ON, pairCells, ROUNDS } from './paired-rule.mjs';
import { amxActive, cellCommand, parseCell, parseRunArgs, report, runAll } from './paired-run.mjs';

const GROUPS = { [ON]: AMX_GROUPS, [OFF]: 'avx512-vnni', [BASE]: null };
const TARGETS = MODELS.map((m) => `${m} pp512`);
const all = (c) => Array(ROUNDS).fill(c);

/// A complete bench at 100 tok/s. `on` and `off` map "<model> <cell>" to that build's change per round,
/// against BFI_AMX=0 and against the base.
function bench(on = {}, off = {}) {
  const runs = [];
  for (let round = 1; round <= ROUNDS; round++) {
    for (const model of MODELS) {
      for (const cell of CELLS) {
        const change = (m) => 1 + (m[`${model} ${cell}`]?.[round - 1] ?? 0);
        for (const engine of ENGINES) {
          const value = 100 * (engine === ON ? change(on) * change(off) : engine === OFF ? change(off) : 1);
          runs.push({ round, model, cell, engine, value, groups: GROUPS[engine] ?? null, tokens: 5, load_pct: round });
        }
      }
    }
  }
  return runs;
}
const targets = (changes) => Object.fromEntries(TARGETS.map((t) => [t, changes]));
const verdict = (on, off) => decide(bench(on, off)).verdict;

test('nine rounds and a 3 % median land it; eight rounds, a smaller median or one file alone do not', () => {
  assert.equal(verdict(targets([...Array(9).fill(0.05), -0.2])), 'lands');
  assert.equal(verdict(targets([...Array(8).fill(0.05), -0.2, -0.2])), 'undecided');
  assert.equal(verdict(targets(all(0.029))), 'undecided');
  assert.equal(verdict({ [TARGETS[0]]: all(0.1) }), 'undecided');
});

test('a loss needs both nine rounds and a median over 2 %, in any cell', () => {
  const at = (changes, cell = `${MODELS[1]} pp8`) => verdict({ ...targets(all(0.1)), [cell]: changes });
  assert.equal(at([...Array(9).fill(-0.05), 0.1]), 'lost');
  assert.equal(at(all(-0.03), `${MODELS[0]} tg128`), 'lost');
  assert.equal(at(all(-0.015)), 'lands');
  assert.equal(at([...Array(8).fill(-0.05), 0.1, 0.1]), 'lands');
});

test('the same build with AMX off may not lose against the base either', () => {
  const lost = decide(bench(targets(all(0.1)), { [`${MODELS[0]} pp64`]: all(-0.03) }));
  assert.equal(lost.verdict, 'lost');
  assert.match(lost.reason, /bfi_off is slower than bfi_base at Qwen3-0\.6B-Q4_K_M pp64/);
  assert.equal(verdict(targets(all(0.1)), { [`${MODELS[0]} pp64`]: all(-0.015) }), 'lands');
});

test('regression: more, fewer, repeated or unknown rounds are an error, not a result', () => {
  // regression: 11 winning rounds of 20 landed.
  const runs = bench(targets(all(0.1)));
  checkComplete(runs);
  assert.throws(() => decide([...runs, { ...runs[0], round: ROUNDS + 1 }]), /twice or not in the rule/);
  assert.throws(() => decide([...runs, runs[0]]), /twice or not in the rule/);
  assert.throws(() => decide([...runs, { ...runs[0], cell: 'pp2048' }]), /twice or not in the rule/);
  assert.throws(() => decide(runs.slice(1)), /1 runs are missing/);
  assert.throws(() => decide([]), /runs are missing/);
});

test('the AMX build failing loses, any other failing is invalid', () => {
  const failed = (engine) => decide(bench(targets(all(0.1))).map((r) => (r.engine === engine && r.round === 3 && r.cell === 'pp4' ? { ...r, value: null, error: 'exit 132' } : r)));
  assert.equal(failed(ON).verdict, 'lost');
  assert.match(failed(ON).reason, /bfi_amx Qwen3-0\.6B-Q4_K_M pp4 round 3 failed: exit 132/);
  for (const engine of ENGINES.filter((e) => e !== ON)) assert.equal(failed(engine).verdict, 'invalid', engine);
});

test('a build that did not run its kernels is refused', () => {
  const says = (engine, groups) => decide(bench(targets(all(0.1))).map((r) => (r.engine === engine ? { ...r, groups } : r)));
  assert.match(says(ON, 'avx512-vnni').reason, /AMX is not active/);
  assert.match(says(ON, null).reason, /AMX is not active/);
  assert.match(says(OFF, AMX_GROUPS).reason, /AMX is not switched off/);
  assert.match(says(OFF, null).reason, /AMX is not switched off/);
  assert.equal(says(OFF, null).verdict, 'invalid');
});

test('changes are per round, whatever the order of the runs', () => {
  const runs = bench({ [TARGETS[0]]: all(0.1).map((c, i) => c * (i + 1)) }).reverse();
  const c = pairCells(runs, ON, OFF).find((x) => `${x.model} ${x.cell}` === TARGETS[0]);
  assert.deepEqual([c.wins, c.losses], [ROUNDS, 0]);
  assert.ok(Math.abs(c.change - 0.55) < 1e-9);
});

test('the runs are interleaved, reversed every other round, and stop at the first that ends the bench', async () => {
  const value = async (engine) => ({ value: 1, groups: GROUPS[engine] ?? null });
  const runs = await runAll(value);
  checkComplete(runs);
  assert.deepEqual(runs.slice(0, 5).map((r) => r.engine), ENGINES);
  assert.deepEqual(runs.filter((r) => r.round === 2).slice(0, 5).map((r) => r.engine), [...ENGINES].reverse());
  const stopped = await runAll(async (engine, _, cell) => (engine === ON && cell === 'pp8' ? { value: null, error: 'exit 1' } : value(engine)));
  assert.equal(stopped.length, 6);
  assert.equal(decide(stopped).verdict, 'lost');
});

test('commands and outputs of both kinds of cell', () => {
  assert.deepEqual(cellCommand(ON, '/b', '/m', 'pp17', 2), ['/b', 'bench', '/m', '--pp', '17', '--tg', '1', '--metrics-json']);
  assert.deepEqual(cellCommand(ON, '/b', '/m', 'tg128', 2), ['/b', 'bench', '/m', '--pp', '4', '--tg', '128']);
  assert.deepEqual(cellCommand('ik_llama', '/l', '/m', 'tg128', 2), ['/l', '-m', '/m', '-p', '0', '-n', '128', '-t', '2', '-r', '1']);
  assert.deepEqual(parseCell(ON, 'pp4', '{"ppTokensPerSec":9.5,"ppPromptTokens":5,"prefillGroups":"amx-int8"}\n', ''), { value: 9.5, groups: 'amx-int8', tokens: 5 });
  assert.deepEqual(parseCell(BASE, 'pp4', '{"ppTokensPerSec":9.5}\n', ''), { value: 9.5, groups: null, tokens: null });
  assert.deepEqual(parseCell('llamacpp', 'pp4', '| m | s | CPU | 2 | pp4 | 43.10 ± 0.00 |\n', ''), { value: 43.1, groups: null, tokens: null });
  const table = '| m | s | cpu | tg128 | 70.00 |\n| m | s | cpu | tg128 (llama-bench method) | 71.50 |\nprefill groups: avx512-vnni\n';
  assert.deepEqual(parseCell(OFF, 'tg128', table, ''), { value: 71.5, groups: 'avx512-vnni', tokens: null });
  assert.equal(parseCell(ON, 'pp4', '', '').value, null, 'no output is no value');
});

test('the report names the host, both builds, whether AMX ran, and each round\'s load', () => {
  const runs = bench(targets(all(0.1)));
  const md = report(runs, decide(runs), { CPU: 'Xeon', [BASE]: '8748f91' });
  assert.match(md, /^# AMX prefill rule: lands/);
  for (const line of ['| CPU | Xeon |', '| AMX active, bfi_amx | yes |', '| AMX active, bfi_off | no |', '| 10 | 10.0 | 10.0 |', '| Qwen3-0.6B-Q8_0 | pp512 | 10 | 0 | +10.0 % | gains |']) assert.ok(md.includes(line), line);
  assert.equal(amxActive(runs, BASE), 'unknown');
  const cut = runs.slice(0, 3).map((r) => (r.engine === ON ? { ...r, value: null } : r));
  assert.match(report(cut, decide(cut), {}), /^# AMX prefill rule: lost/);
});

test('every option is needed and no other is taken', () => {
  assert.throws(() => parseRunArgs(['--rounds', '20']), /bad option --rounds/);
  assert.throws(() => parseRunArgs(['--out', 'o']), /missing --threads/);
});
