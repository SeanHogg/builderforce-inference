// Run: node --test bench/run-probe.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';

import { probe } from './release-probe.mjs';
import { runProbe } from './run-probe.mjs';

const ANSWER = 'console.log("Paris"); console.error("ended: stop after 1 tokens");';
const HANG = 'setInterval(() => {}, 1000);';

/** A fake probe that runs `code`: its result, and the lines about kills. */
async function run(code, limitMs = 60_000, exitMs = 500) {
  const lines = [];
  const result = await runProbe(process.execPath, ['-e', code], process.env, limitMs, { exitMs, log: (line) => lines.push(line) });
  return { ...result, lines };
}

/** Whether the process still runs, given a moment to end. */
async function survives(pid) {
  for (let tries = 0; tries < 50; tries++) {
    try {
      process.kill(pid, 0);
    } catch {
      return false;
    }
    await new Promise((next) => setTimeout(next, 100));
  }
  return true;
}

test('a probe that exits by itself keeps its code and output', async () => {
  const { code, out, lines } = await run(ANSWER);
  assert.deepEqual([code, out, lines], [0, 'Paris\n', []]);
});

test('regression: a probe that answered and never exits is killed soon, and its answer counts', async () => {
  // regression: the check waited 40 minutes for it, of the job's 45, and then dropped the answer.
  const { code, out, err, seconds, lines } = await run(ANSWER + HANG);
  assert.deepEqual([code, out], [0, 'Paris\n']);
  assert.deepEqual(lines, ['probe killed: answered and did not exit in 0.5 s']);
  assert.match(err, /^ended: stop after 1 tokens\nprobe killed: answered/);
  assert.ok(seconds < 30, `${seconds} s`);
});

test('a probe that hangs without its answer fails at the limit', async () => {
  for (const [code, why] of [
    [HANG, 'no answer after 1 s'],
    ['console.log("Par");' + HANG, 'no answer after 1 s'],
    ['process.stderr.write("ended: stop after 1");' + HANG, 'no answer after 1 s'],
    ['console.error("ended: stop after 1 tokens");' + HANG, 'ended without its text and did not exit in 0.5 s'],
  ]) {
    const r = await run(code, 1000);
    assert.equal(r.code, null, code);
    assert.deepEqual(r.lines, [`probe killed: ${why}`], code);
    assert.ok(r.err.endsWith(`error: probe killed: ${why}\n`), r.err);
  }
});

test('a probe that answered and exits with an error fails', async () => {
  const { code, lines } = await run(`${ANSWER} process.exitCode = 3;`);
  assert.deepEqual([code, lines], [3, []]);
  const late = await run(`${ANSWER} setTimeout(() => process.exit(4), 200);`, 60_000, 20_000);
  assert.deepEqual([late.code, late.lines], [4, []]);
});

test('what a killed probe started is killed with it', async () => {
  const child = `const c = require('node:child_process').spawn(process.execPath, ['-e', '${HANG}'], { stdio: 'ignore' });`;
  for (const [end, limitMs, code] of [['console.error("ended: stop after 1 tokens");', 60_000, 0], ['', 3000, null]]) {
    const r = await run(`${child} console.log(c.pid); ${end} ${HANG}`, limitMs);
    assert.equal(r.code, code);
    assert.ok(Number(r.out) > 0, r.out);
    assert.equal(await survives(Number(r.out)), false, 'the child of a killed probe');
  }
});

test('the release probe runs its builds this way: one that hangs after its answer ran', async () => {
  const fake = (code) => (_exe, _args, env, limitMs) => runProbe(process.execPath, ['-e', code], env, limitMs, { exitMs: 500, log: () => {} });
  const ran = async (code) => (await probe({ kind: 'web', bin: 'b' }, 'a', '/m/a.gguf', fake(code))).ran;
  assert.deepEqual([await ran(ANSWER + HANG), await ran(`${ANSWER} process.exitCode = 3;`)], [true, false]);
});
