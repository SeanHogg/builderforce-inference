import { test } from 'node:test';
import assert from 'node:assert/strict';
import { makeDmg } from './make-dmg.mjs';

const OK = { status: 0, stderr: '' };
const BUSY = { status: 1, stderr: 'hdiutil: create failed - Resource busy\n' };

/** Runs makeDmg against a list of hdiutil results. */
function attempt(results) {
  const calls = [];
  const waits = [];
  const lines = [];
  let error = null;
  try {
    makeDmg('app', 'out.dmg', {
      run: (args) => { calls.push(args); return results[calls.length - 1]; },
      wait: (ms) => waits.push(ms),
      log: (line) => lines.push(line),
    });
  } catch (e) {
    error = e;
  }
  return { calls, waits, attempts: lines.filter((line) => line.includes('attempt')), error };
}

test('regression: a busy volume gets another attempt, and every attempt is logged', () => {
  // regression: Synapse run 51778344984 lost the Intel Mac installer to one "Resource busy".
  const { calls, waits, attempts, error } = attempt([BUSY, OK]);
  assert.equal(error, null);
  assert.deepEqual(calls[1], calls[0]);
  assert.equal(calls[0].at(-1), 'out.dmg');
  assert.equal(waits.length, 1);
  assert.deepEqual(attempts, ['hdiutil create, attempt 1 of 3: failed (exit 1)', 'hdiutil create, attempt 2 of 3: ok']);
});

test('regression: a volume that stays busy fails after three attempts with the error of hdiutil', () => {
  const { calls, waits, attempts, error } = attempt([BUSY, BUSY, BUSY, OK]);
  assert.equal(calls.length, 3);
  assert.equal(waits.length, 2);
  assert.equal(attempts.length, 3);
  assert.match(error.message, /exit 1\): hdiutil: create failed - Resource busy$/);
});

test('regression: any other failure is not repeated', () => {
  for (const result of [
    { status: 1, stderr: 'hdiutil: create failed - No space left on device\n' },
    { status: 1, stderr: 'hdiutil: detach failed - Resource busy\n' },
    { status: null, error: new Error('spawnSync hdiutil ENOENT') },
  ]) {
    const { calls, waits, error } = attempt([result, OK]);
    assert.equal(calls.length, 1);
    assert.equal(waits.length, 0);
    assert.match(error.message, /^hdiutil failed/);
  }
});
