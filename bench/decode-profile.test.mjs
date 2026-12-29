// Run: node --test bench/decode-profile.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { classifyProfileRun, runHeader, parseProfileArgs, DECODE_TOKENS } from './decode-profile.mjs';
import { parseForwardMs, engineGapLine, engineSection } from './decode-profile.mjs';
import { pairCode, profileOnce } from './decode-profile.mjs';
import { shouldRetry, machineBusyPct, loadavg, kv, spawnCapture, LOAD_LIMIT_PCT } from './engines-bench.mjs';
import { runOnce, PP, TG } from './engines-bench.mjs';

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

const PROFILE_OUT = 'model m.gguf\nthreads 2, simd Avx2Fma, 64 decodes after a 4-token prompt, KV F32\nforward 30.152 ms/token (33.17 tok/s), greedy sampler 1.029 ms/token\n| op | calls/token |\n';
const BENCH_OUT = '| model | size | backend | test | t/s |\n| m.gguf | 610 MiB | cpu | pp512 | 136.08 |\n| m.gguf | 610 MiB | cpu | tg128 | 25.17 |\nrates: pp = ...\n';

test('parseProfileArgs takes an optional --bfi for the engine-path run', () => {
  const o = parseProfileArgs(['--exe', '/p/dp', '--bfi', '/p/bfi', '--model', 'a=/m/a.gguf', '--threads', '2']);
  assert.equal(o.bfi, '/p/bfi');
  assert.equal(parseProfileArgs(['--exe', '/p/dp']).bfi, undefined, 'no --bfi: no engine-path run');
});

test('parseForwardMs reads decode_profile forward line, null without one', () => {
  assert.equal(parseForwardMs(PROFILE_OUT), 30.152);
  assert.equal(parseForwardMs('greedy sampler 1.0 ms/token'), null);
});

test('regression: the engine-path gap is the same-job bfi bench tg against the same-job forward', () => {
  // The x64 numbers the gap was first read from (forward 30.152 ms, tg128 25.17 t/s), here in one job.
  const line = engineGapLine(30.152, 25.17);
  assert.match(line, /^engine path \(bfi bench tg128\): 39\.730 ms\/token vs decode_profile forward 30\.152 ms\/token/);
  assert.match(line, /engine - forward = \+9\.578 ms\/token \(\+31\.8% of the forward\)$/);
  assert.match(engineGapLine(17.6, 1000 / 17.1), /= -0\.500 ms\/token \(-2\.8% of the forward\)$/, 'an engine faster than the forward is a negative gap');
  assert.match(engineGapLine(null, 25), /no reading/);
  assert.match(engineGapLine(30, null), /no reading/);
});

test('regression: the engine section is the engines bench output plus the gap line, empty without --bfi', () => {
  assert.equal(engineSection(null, 30.152), '');
  const s = engineSection({ code: 0, out: BENCH_OUT, err: '', during_load_pct: 1.5 }, parseForwardMs(PROFILE_OUT));
  assert.match(s, new RegExp(`^\\n## engine path: bfi bench --pp ${PP} --tg ${TG} \\(exit 0, other load during 1.5%\\)\\n\\n`));
  assert.ok(s.includes(BENCH_OUT), 'the raw bfi bench output is kept');
  assert.equal(s.trimEnd().split('\n').pop(), engineGapLine(30.152, 25.17));
});

test('regression: the engine-path run is the engines bench launcher, bfi bench --pp 512 --tg 128', async () => {
  // A stand-in exe: only the arguments runOnce builds are checked (node exits non-zero on them).
  const r = await runOnce('bfi', process.execPath, '/m/x.gguf', 2);
  assert.deepEqual(r.args, ['bench', '/m/x.gguf', '--pp', String(PP), '--tg', String(TG)]);
  assert.deepEqual([PP, TG], [512, 128]);
});

/// Fake deps for profileOnce: scripted load readings in call order, canned run results.
function fakeDeps({ loads, run, bench }) {
  const calls = [];
  const queue = [...loads];
  return {
    calls,
    deps: {
      machineBusyPct: async () => queue.shift() ?? null,
      spawnCapture: async (exe) => (calls.push(`spawn ${exe}`), run),
      runOnce: async (name, exe) => (calls.push(`bench ${exe}`), bench),
    },
  };
}

test('regression: load right after decode_profile is classified, even when it stopped before the bench ended', async () => {
  const over = LOAD_LIMIT_PCT + 10;
  const { deps } = fakeDeps({ loads: [0, over, 0], run: { code: 0, out: PROFILE_OUT }, bench: { code: 0, out: BENCH_OUT, during_load_pct: 0 } });
  const r = await profileOnce({ exe: '/p/dp', bfi: '/p/bfi', threads: 2 }, '/m/x.gguf', deps);
  assert.deepEqual(r.loads, [0, over, 0, 0], 'pre, after decode_profile, during the bench, after the bench');
  assert.equal(r.outcome.loaded, true, 'a forward measured under load is never marked clean');
  const alone = await profileOnce({ exe: '/p/dp', threads: 2 }, '/m/x.gguf', fakeDeps({ loads: [0, over], run: { code: 0, out: PROFILE_OUT } }).deps);
  assert.equal(alone.outcome.loaded, true, 'without --bfi too');
});

test('regression: a short tg run gives no gap reading', () => {
  const short = `${BENCH_OUT}tg128: generated 33 of 128 requested tokens (stopped early); its t/s is over the 33 forwarded\n`;
  const s = engineSection({ code: 0, out: short, err: '' }, 30.152);
  assert.equal(s.trimEnd().split('\n').pop(), 'engine path (bfi bench tg128): no reading (short tg: generated 33 of 128)');
});

test('regression: a failed decode_profile skips the bench', async () => {
  const { calls, deps } = fakeDeps({ loads: [0, 0, 0], run: { code: 2, out: '' }, bench: { code: 0, out: BENCH_OUT } });
  const r = await profileOnce({ exe: '/p/dp', bfi: '/p/bfi', threads: 2 }, '/m/x.gguf', deps);
  assert.deepEqual(calls, ['spawn /p/dp'], 'no bench after a failed profile');
  assert.equal(r.bench, null);
  assert.equal(r.code, 2);
  assert.equal(r.outcome.failed, true);
  assert.equal(engineSection(r.bench, null), '');
});

test('regression: a bench that exits 0 without a tg128 row is a failed pair, and is redone', async () => {
  const noRow = { code: 0, out: '| model | size | backend | test | t/s |\n', during_load_pct: 0 };
  assert.equal(pairCode({ code: 0 }, noRow), 1);
  assert.equal(pairCode({ code: 0 }, { code: 0, out: BENCH_OUT }), 0);
  assert.equal(pairCode({ code: 0 }, null), 0, 'no --bfi: only decode_profile counts');
  assert.equal(pairCode({ code: 3 }, null), 3);
  const r = await profileOnce({ exe: '/p/dp', bfi: '/p/bfi', threads: 2 }, '/m/x.gguf', fakeDeps({ loads: [0, 0, 0], run: { code: 0, out: PROFILE_OUT }, bench: noRow }).deps);
  assert.equal(r.outcome.failed, true);
  assert.equal(shouldRetry(r.outcome, 1), true);
});

test('regression: the load helpers the profile reuses are exported from engines-bench', async () => {
  assert.deepEqual(kv('a=b=c'), ['a', 'b=c']);
  const busy = await machineBusyPct(10);
  assert.ok(busy === null || (busy >= 0 && busy <= 100), 'null without a reading, else a percentage');
  const la = loadavg();
  assert.ok(la === null || la >= 0);
  assert.equal(shouldRetry({ failed: false, loaded: true }, 1), true, 'a loaded profile run is redone');
});
