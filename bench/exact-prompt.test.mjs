import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { exactCommand, exactSample, report } from './exact-prompt.mjs';
import { shouldRetry } from './engines-bench.mjs';
import { parseLengthArgs } from './prefill-lengths.mjs';

test('the CLI correction applies only to bfi and its measured pp count is mandatory even on loaded attempts', () => {
  assert.deepEqual(exactCommand('bfi', 'b', 'm', 2), ['b', 'bench', 'm', '--pp', '511', '--tg', '1', '--metrics-json']);
  const sample = (ppPromptTokens, pre) => exactSample('bfi', {
    code: 0, out: JSON.stringify({ ppPromptTokens, promptTokens: 512, ppTokensPerSec: 10, tgTokensPerSec: 99 }),
  }, pre, 0);
  assert.deepEqual(sample(512, 25), { ppPromptTokens: 512, pp: 10, failed: false, loaded: false });
  for (const n of [511, 513, '512', undefined]) assert.throws(() => sample(n, 80), /ppPromptTokens/);
});

test('each llama-bench reads pp512 once with no generation', () => {
  for (const engine of ['llamacpp_prebuilt', 'llamacpp_source', 'ik_llama']) {
    assert.deepEqual(exactCommand(engine, 'l', 'm', 4), ['l', '-m', 'm', '-p', '512', '-n', '0', '-t', '4', '-r', '1']);
    const sample = out => exactSample(engine, { code: 0, out }, 0, 0);
    assert.equal(sample('| m | pp512 | 12.34 ± 0.00 |').pp, 12.34);
    assert.throws(() => sample('| pp513 | 10 |'), /pp512/);
    assert.throws(() => sample('| pp512 | 10 |\n| pp513 | 10 |'), /pp512/);
  }
});

test('load checks, retries and the verdict floor apply to prompt rates alone', () => {
  const clean = { code: 0, out: '| pp512 | 100 |' };
  for (const [pre, during_load_pct, post] of [[26, 0, 0], [0, 26, 0], [0, 0, 26]]) {
    const sample = exactSample('ik_llama', { ...clean, during_load_pct }, pre, post);
    assert.ok(sample.loaded && shouldRetry(sample, 1));
  }
  const failed = exactSample('ik_llama', { ...clean, code: 1 }, 0, 0);
  assert.ok(failed.failed && shouldRetry(failed, 1) && !shouldRetry(failed, 2));
  const rows = [
    ...[10, 15, 20].map(pp => ({ model: 'm', engine: 'bfi', pp })),
    ...[1, 3].map(pp => ({ model: 'm', engine: 'ik_llama', pp })),
    { model: 'm', engine: 'ik_llama', ...failed },
    { model: 'm', engine: 'ik_llama', ...exactSample('ik_llama', clean, 0, 26) },
  ];
  const md = () => report(rows, ['m'], ['bfi', 'ik_llama'], 2);
  assert.match(md(), /ik_llama \| 2 \| 1 \| 1 \| 2.00 \(1.00–3.00\) \| insufficient samples/);
  rows.push({ model: 'm', engine: 'ik_llama', pp: 2 });
  assert.match(md(), /faster/);
  assert.doesNotMatch(md(), /tg|decode/i);
});

test('read-only supplement keeps the five pinned files, toolchain, cache keys and physical thread count', () => {
  const read = file => readFileSync(new URL(`../.github/workflows/${file}.yml`, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
  const workflow = read('exact-prompt');
  const original = read('bench-engines');
  assert.match(workflow, /on:\n  push:\n    branches: \[try\/exact-prompt-\*\]\n\npermissions:\n  contents: read\n\njobs:/);
  assert.doesNotMatch(workflow, /inputs\.|bfi_a|workflow_dispatch|secrets\.|: write/);
  assert.match(workflow, /BFI_SHA: 6dbd66120f193d08fca0a835988c90055136a068/);
  assert.match(workflow, /ref: \$\{\{ env.BFI_SHA \}\}/);
  assert.match(workflow, /LLAMA_TAG: b13628\n      IK_SHA: 4b410dc16a0a1a2857d2744f7e29f3e4a2145273/);
  assert.match(workflow, /uses: actions\/upload-artifact@v4\n        if: always\(\)/);
  for (const line of original.split('\n')) {
    if (/^\s+(?:runner:|prebuilt_asset:|toolchain:|key:|CMAKE_FLAGS:|[A-Z0-9_]+_REV:|THREADS=|get Qwen|get Bonsai|[a-f0-9]{64} models\/)/.test(line)) {
      assert.ok(workflow.includes(line.replace('inputs.llama_tag', 'env.LLAMA_TAG').replace('inputs.ik_sha', 'env.IK_SHA')), line);
    }
  }
  const command = workflow.replace(/ +\\\n\s*/g, ' ').match(/node repo\/bench\/exact-prompt\.mjs (.+)/)[1];
  const opts = parseLengthArgs(command.replace('$THREADS', '4').replaceAll('"', '').split(/\s+/));
  assert.equal(opts.rounds, 7);
  assert.deepEqual(opts.lengths, [512]);
  assert.equal(opts.threads, 4);
  assert.deepEqual(opts.engine.map(s => s.split('=')[0]), ['llamacpp_prebuilt', 'bfi', 'llamacpp_source', 'ik_llama']);
  const models = ['Qwen3-0.6B-Q4_K_M', 'Qwen3-0.6B-Q8_0', 'Qwen3-1.7B-Q4_K_M', 'Qwen3-4B-Q4_K_M', 'Bonsai-1.7B-Q1_0'];
  assert.deepEqual(opts.model, models.map(m => `${m}=$PWD/models/${m}.gguf`));
});
