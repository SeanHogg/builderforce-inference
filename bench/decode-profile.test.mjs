// Run: node --test bench/decode-profile.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { classifyProfileRun, runHeader, parseProfileArgs, DECODE_TOKENS } from './decode-profile.mjs';
import { shouldRetry, machineBusyPct, loadavg, kv, spawnCapture, LOAD_LIMIT_PCT } from './engines-bench.mjs';

test('parseProfileArgs takes one --exe and the models, and rejects anything else', () => {
  const o = parseProfileArgs(['--exe', '/p/dp', '--model', 'a=/m/a.gguf', '--model', 'b=/m/b.gguf', '--threads', '4', '--rounds', '3', '--out', 'o']);
  assert.deepEqual(o, { exe: '/p/dp', model: ['a=/m/a.gguf', 'b=/m/b.gguf'], rounds: 3, threads: 4, out: 'o' });
  assert.throws(() => parseProfileArgs(['--engine', 'x=/p']), /unknown option --engine/);
  assert.throws(() => parseProfileArgs(['--pair', 'a:b']), /unknown option --pair/);
  assert.throws(() => parseProfileArgs(['--meta', 'k=v']), /unknown option --meta/);
  assert.throws(() => parseProfileArgs(['--exe']), /missing value/);
  assert.throws(() => parseProfileArgs(['stray']), /unexpected argument/);
});

test('spawnCapture returns the exit code and both streams, and kills a run past its timeout', async () => {
  const ok = await spawnCapture(process.execPath, ['-e', 'console.log("hi"); console.error("warn"); process.exit(3)']);
  assert.equal(ok.code, 3);
  assert.equal(ok.out.trim(), 'hi');
  assert.equal(ok.err.trim(), 'warn');
  let spawned = 0;
  const slow = await spawnCapture(process.execPath, ['-e', 'setTimeout(() => {}, 60000)'], process.env, 200, () => spawned++);
  assert.notEqual(slow.code, 0, 'SIGKILLed: no clean exit');
  assert.equal(spawned, 1, 'onSpawn ran once');
  const missing = await spawnCapture('/definitely/not/a/binary', []);
  assert.equal(missing.code, -1);
  assert.match(missing.err, /ENOENT/);
});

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
