import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { DEFAULT_MIN_SAMPLES, LOAD_LIMIT_PCT, PP, TG, parseArgs } from '../bench/engines-bench.mjs';

const workflow = readFileSync(new URL('../.github/workflows/bench-engines.yml', import.meta.url), 'utf8')
  .replaceAll('\r\n', '\n');
const models = ['Qwen3-0.6B-Q4_K_M', 'Qwen3-0.6B-Q8_0', 'Qwen3-1.7B-Q4_K_M', 'Qwen3-4B-Q4_K_M', 'Bonsai-1.7B-Q1_0'];

test('all tiers share one interleaved engine comparison and the standard gates', () => {
  const commands = workflow.replace(/ +\\\n\s*/g, ' ').match(/node repo\/bench\/engines-bench\.mjs .+/g);
  assert.equal(commands?.length, 1);
  const args = commands[0].split(' --meta ')[0].replace('node repo/bench/engines-bench.mjs ', '')
    .replace('${{ inputs.rounds }}', '7').replace('$THREADS', '4').replaceAll('"', '').split(/\s+/);
  const options = parseArgs(args);
  assert.match(workflow, /!inputs\.engines \|\| inputs\.rounds != '7'/);
  assert.deepEqual([options.rounds, options.threads, PP, TG, LOAD_LIMIT_PCT, DEFAULT_MIN_SAMPLES], [7, 4, 512, 128, 25, 3]);
  assert.deepEqual(options.model, models.map(m => `${m}=$PWD/models/${m}.gguf`));
  assert.ok(options.engine.includes('bfi_b=$PWD/target-b/release/bfi'));
  for (const rival of ['bfi_a', 'llamacpp_source', 'llamacpp_prebuilt', 'ik_llama']) {
    assert.ok(options.engine.some(e => e.startsWith(rival + '=')));
    assert.ok(options.pair.includes('bfi_b:' + rival));
  }
  assert.doesNotMatch(commands[0], /--(?:draft|spec)/);
});

test('4B uses the verified HF revision and CPU run digest even on cache hits', () => {
  const beforeRun = workflow.split('node repo/bench/engines-bench.mjs')[0];
  assert.match(beforeRun, /QWEN3_4B_REV: 22c9fc8a8c7700b76a1789366280a6a5a1ad1120\n/);
  assert.match(beforeRun, /key: bench-models-.*env\.QWEN3_4B_REV/);
  assert.ok(beforeRun.includes('get Qwen3-4B-Q4_K_M.gguf "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/$QWEN3_4B_REV/Qwen3-4B-Q4_K_M.gguf"'));
  const checks = beforeRun.split('| sha256sum -c -')[0];
  assert.ok(checks.length < beforeRun.length);
  assert.ok(checks.includes('f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a models/Qwen3-4B-Q4_K_M.gguf'));
});

test('actual prompt counts stay separate from speed samples', () => {
  const after = workflow.split('node repo/bench/prefill-lengths.mjs')[1];
  assert.match(after, /target-b\/release\/bfi bench "\$model" --pp 512 --tg 1 --metrics-json .*\.ppPromptTokens/);
  assert.match(after, /cat bench-out\/pp-counts\.md >> "\$GITHUB_STEP_SUMMARY"/);
  assert.match(after, /path: \|[\s\S]*?\n +bench-out\/pp-counts\.md\n/);
});
