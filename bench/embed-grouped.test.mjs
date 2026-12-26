// Run: node --test bench/embed-grouped.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { REFERENCE, TEXT_COUNT, THREADS, WAYS, WIDTH, groupedVerdict, groupedWeights, readRuns } from './embed-grouped.mjs';
import { TEXTS } from './embed-parity-texts.mjs';
import { END } from './embed-parity.mjs';

/** A row of its own per text: a unit vector along axis `i`. The first text is a cut one. */
const row = (i) => ({ ids: [i, END], cut_tokens: i === 0 ? 3 : 0, vector: Array.from({ length: WIDTH }, (_, k) => (k === i ? 1 : 0)), ms: 1 });
const rows = () => Array.from({ length: TEXT_COUNT }, (_, i) => row(i));
const NAMES = WAYS.flatMap((way) => THREADS.map((t) => `${way}-${t}`));
const runs = () => Object.fromEntries(NAMES.map((name) => [name, { rows: rows(), grouped: name.startsWith('gguf') ? 0 : 2 }]));
const failures = (change) => {
  const all = runs();
  change(all);
  return groupedVerdict(all).failures.join('; ');
};

test('nine equal runs of the 28 texts pass', () => {
  assert.equal(TEXTS.length, TEXT_COUNT);
  assert.equal(NAMES.length, 9);
  const result = groupedVerdict(runs());
  assert.deepEqual(result.failures, []);
  assert.equal(result.lines.length, 9);
});

test('any other id, cut or bit of a vector in any run fails', () => {
  for (const name of NAMES.filter((n) => n !== REFERENCE)) {
    assert.match(failures((r) => { r[name].rows[5].ids = [6, END]; }), new RegExp(`${name}, text 5: other ids`));
    assert.match(failures((r) => { r[name].rows[5].cut_tokens = 1; }), new RegExp(`${name}, text 5: other cut`));
    assert.match(failures((r) => { r[name].rows[5].vector[0] = -0; }), new RegExp(`${name}, text 5: other vector`));
    assert.match(failures((r) => { r[name].rows[5].vector[5] = 1 - 2 ** -24; }), new RegExp(`${name}, text 5: other vector`));
  }
});

test('a missing run or missing rows fail', () => {
  assert.match(failures((r) => { delete r['auto-4']; }), /auto-4: not run/);
  assert.match(failures((r) => { r['groups-2'].rows.pop(); }), /groups-2: 27 rows/);
  assert.match(failures((r) => { for (const n of NAMES) r[n].rows = []; }), /gguf-1: 0 rows/);
});

test('groups must be used when forced, and never in the GGUF rows runs', () => {
  assert.match(failures((r) => { r['groups-4'].grouped = 0; }), /groups-4: no weight in groups/);
  assert.match(failures((r) => { r[REFERENCE].grouped = 1; }), /gguf-1: 1 weights in groups, none allowed/);
  assert.equal(failures((r) => { for (const t of THREADS) r[`auto-${t}`].grouped = 0; }), '', 'auto may keep rows');
});

test('runs that agree on nothing worth comparing fail', () => {
  const all = (change) => failures((r) => { for (const n of NAMES) r[n].rows.forEach(change); });
  assert.match(all((x) => { x.vector = []; }), /not 1024 finite numbers/);
  assert.match(all((x) => { x.vector[1023] = null; }), /not 1024 finite numbers/);
  assert.match(all((x) => { x.vector.fill(0); }), /not of length 1.*only 1 different vectors/);
  assert.match(all((x) => { x.ids = []; }), /end token/);
  assert.match(all((x) => { delete x.cut_tokens; }), /cut_tokens is undefined/);
  assert.match(all((x) => { x.cut_tokens = 0; }), /no text was cut/);
});

test('only the marker of a Q8_0 weight counts', () => {
  assert.equal(groupedWeights('GROUPED 8 64x1024\nwarning\nGROUPED 8 32x64\nGROUPED 12 16x256\n'), 2);
  assert.equal(groupedWeights(''), 0);
});

test('each run is read from its own files', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'embed-grouped-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  for (const [name, run] of Object.entries(runs())) {
    writeFileSync(join(dir, `${name}.jsonl`), `${run.rows.map((r) => JSON.stringify(r)).join('\n')}\n`);
    writeFileSync(join(dir, `${name}.err`), 'GROUPED 8 16x32\n'.repeat(run.grouped));
  }
  assert.deepEqual(groupedVerdict(readRuns(dir)).failures, []);
});
