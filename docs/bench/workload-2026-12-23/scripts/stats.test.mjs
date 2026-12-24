// node --test docs/bench/workload-2026-12-23/scripts/stats.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { med } from './stats.mjs';

test('regression: med is the shared median of stats-agent and stats-spec', () => {
  assert.equal(med([3, 1, 2]), 2);
  assert.equal(med([4, 1, 3, 2]), 2.5);
  assert.ok(Number.isNaN(med([])));
  const input = [5, 1, 4];
  med(input);
  assert.deepEqual(input, [5, 1, 4], 'the input is not sorted in place');
});
