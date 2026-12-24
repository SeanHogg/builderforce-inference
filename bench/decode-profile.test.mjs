// Run: node --test bench/decode-profile.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { classifyProfileRun, runHeader, DECODE_TOKENS } from './decode-profile.mjs';
import { shouldRetry, machineBusyPct, loadavg, kv, LOAD_LIMIT_PCT } from './engines-bench.mjs';

test('classifyProfileRun flags a non-zero exit and any load above the engines-bench limit', () => {
  assert.deepEqual(classifyProfileRun(0, [1, 2]), { failed: false, loaded: false });
  assert.deepEqual(classifyProfileRun(1, [null, null]), { failed: true, loaded: false });
  assert.equal(classifyProfileRun(0, [1, LOAD_LIMIT_PCT + 1]).loaded, true);
  assert.equal(classifyProfileRun(0, [LOAD_LIMIT_PCT, null]).loaded, false);
});

test('runHeader names the model, round, threads, decode count and load', () => {
  const h = runHeader({ model: 'm', round: 2, attempt: 1, threads: 4, pre: 3.5, post: null, code: 0, loaded: true });
  assert.match(h, /^# m round 2 attempt 1: threads 4, decode 64, exit 0, other load before 3.5% after n\/a%, LOADED\n\n$/);
  assert.equal(DECODE_TOKENS, 64);
});

test('regression: the load helpers the profile reuses are exported from engines-bench', async () => {
  assert.deepEqual(kv('a=b=c'), ['a', 'b=c']);
  const busy = await machineBusyPct(10);
  assert.ok(busy === null || (busy >= 0 && busy <= 100), 'null off Linux, a percentage on it');
  const la = loadavg();
  assert.ok(la === null || la >= 0);
  assert.equal(shouldRetry({ failed: false, loaded: true }, 1), true, 'a loaded profile run is redone');
});
