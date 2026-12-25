// Run: node --test bench/prefill-lengths.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { lengthCommand, lengthReport, parseLengthArgs, parseLengthRun } from './prefill-lengths.mjs';

test('parseLengthArgs reads lists and numbers and rejects anything else', () => {
  const o = parseLengthArgs(['--engine', 'bfi_a=/p/a', '--engine', 'x=/p/b', '--model', 'm=/m', '--lengths', '64,1024', '--threads', '2', '--rounds', '3', '--out', 'o']);
  assert.deepEqual(o, { engine: ['bfi_a=/p/a', 'x=/p/b'], model: ['m=/m'], lengths: [64, 1024], rounds: 3, threads: 2, out: 'o' });
  assert.throws(() => parseLengthArgs(['--pair', 'a:b']), /unknown option --pair/);
  assert.throws(() => parseLengthArgs(['--out']), /missing value/);
});

test('a run is read from bfi metrics json or a llama-bench row, the rest null', () => {
  const bfi = parseLengthRun('{"loadMs":12.5,"residentBytes":2097152,"ppTokensPerSec":300.5}\n', 'note\npeak_kb 2048\n', 128);
  assert.deepEqual(bfi, { pp: 300.5, peak_mb: 2, load_ms: 12.5, resident_mb: 2 });
  const llama = parseLengthRun('| m | s | CPU | 2 | pp128 | 435.10 ± 0.00 |\n', 'peak_kb 1024\n', 128);
  assert.deepEqual(llama, { pp: 435.1, peak_mb: 1, load_ms: null, resident_mb: null });
  assert.equal(parseLengthRun('| pp512 | 9.0 |', '', 128).pp, null, 'another length is not this one');
});

test('the commands ask for prefill only, and the report says unmeasured where nothing was printed', () => {
  assert.deepEqual(lengthCommand('bfi_a', '/b', '/m', 128, 2), ['/b', 'bench', '/m', '--pp', '128', '--tg', '1', '--metrics-json']);
  assert.deepEqual(lengthCommand('ik', '/l', '/m', 128, 2), ['/l', '-m', '/m', '-p', '128', '-n', '0', '-t', '2', '-r', '1']);
  const rows = [3, 1, 2].map((pp) => ({ model: 'm', n: 128, engine: 'ik', pp, peak_mb: 5, load_ms: null, resident_mb: null }));
  assert.match(lengthReport(rows, [128], ['ik'], ['m']), /\| 128 \| ik \| 3 \| 2\.0 \(1\.0-3\.0\) \| 5 \(5-5\) \| unmeasured \| unmeasured \|/);
});
