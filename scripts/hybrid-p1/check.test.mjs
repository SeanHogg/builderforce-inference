import assert from 'node:assert/strict';
import test from 'node:test';
import { contexts, controls, turns, sha } from './fixtures.mjs';
import { parseFixed } from './measure.mjs';
import { tasks, score } from './quality.mjs';
import { chat } from './session.mjs';
import { report } from './report.mjs';

test('regression: both passes must replay the reviewed models and identical requests', () => {
  const checkpoints = Object.fromEntries(contexts.map(c => [c, turns(c)]));
  assert.equal(sha(JSON.stringify({ controls, checkpoints })), '08d0f8fe44f79b9aa32fd93e5d9049527b4e3f008d6c84ca54b69c64e0b69cdf');
  assert.equal(parseFixed('| a | tg64 | 12.0 |\n| a | tg64 (llama-bench method) | 11.4 |'), 11.4);
  assert.throws(() => parseFixed('| a | tg64 | 12.0 |'));
});

test('regression: measure actual content, validate usage and reject stream disagreement', async () => {
  const completion = {
    choices: [{ message: { content: ' yes' }, finish_reason: 'stop' }], reusedPrefixTokens: 3,
    usage: { prompt_tokens: 7, completion_tokens: 2, prompt_tokens_details: { cached_tokens: 3 } },
  };
  const engine = { chat: async (_, emit) => {
    for (const content of [' ', 'yes']) emit(JSON.stringify({ choices: [{ delta: { content } }] }));
    return JSON.stringify(completion);
  } };
  const good = await chat(engine, '{}');
  assert.equal(good.outputHash, sha(' yes'));
  assert.equal(good.cached, 3);
  completion.choices[0].message.content = 'green';
  await assert.rejects(chat(engine, '{}'), /stream differs/);
  completion.choices[0].message.content = ' yes';
  completion.reusedPrefixTokens = 0;
  await assert.rejects(chat(engine, '{}'));
});

test('regression: a missing round, false hit or changed completion cannot pass', () => {
  const manifest = { rounds: 1, binaries: { base: {}, candidate: {} } };
  const samples = [];
  for (const { name: model } of controls) for (const context of contexts) for (const build of Object.keys(manifest.binaries)) {
    const push = (mode, result) => samples.push({ round: 1, model, context, build, mode, result });
    if (context === 'short') push('fixed', { rate: 1 });
    push('cli', { ppPromptTokens: 64, completionTokens: 64, outputHash: sha('ok'), ppTokensPerSec: 3,
      tgTokensPerSec: 4, peakMemoryBytes: 7, residentBytes: 2, loadMs: 5 });
    for (const mode of ['on', 'off']) {
      const answers = {};
      for (const [key, request] of Object.entries(turns(context))) {
        answers[key] = { requestHash: sha(request), outputHash: sha(key === 'follow' ? 'follow' : 'ok'),
          prompt: context === '2k' ? 2030 : 40, generated: 2, finish: 'stop',
          firstTextMs: 2, endToEndTokensPerSec: 3, cached: mode === 'on' && key === 'replay' ? 20 : 0 };
      }
      push(mode, { loadMs: 8, peakBytes: 10, answers });
    }
  }
  assert.deepEqual(report(samples, manifest).errors, []);
  const last = samples.at(-1).result.answers.follow;
  last.outputHash = sha('changed');
  last.cached = 10;
  assert.equal(report(samples, manifest).errors.length, 2);
  assert.throws(() => report(samples.slice(1), manifest));
});

test('regression: freeze the three checks and reject extra text, wrong case and formatting', () => {
  assert.equal(sha(JSON.stringify(tasks)), 'fcdfc19ed33df6ff443ac1d67822907d749a5aca92b50d4220390a9d8aaef824');
  for (const task of tasks) {
    assert(score(task, ' ' + task.expected + '\n'));
    assert(!score(task, 'Answer: ' + task.expected));
    assert(!score(task, task.expected + '.'));
  }
  assert(!score(tasks[2], 'GREEN'));
});

import { verdict } from './checkpoint-rule.mjs';

test('regression: all checkpoint thresholds apply to the same three alternating pairs', () => {
  function assess(patch = {}, identical = true) {
    const samples = [];
    for (const build of ['base', 'candidate']) for (let i = 0; i < 3; i++) {
      const c = build === 'candidate';
      const change = c ? patch : {};
      samples.push({ build, peakBytes: (1024 + (change.memory ?? (c ? 160 : 0))) * 2 ** 20,
        answers: { initial: { firstTextMs: change.initial ?? 100 }, replay: { firstTextMs: change.replay ?? 5 },
          follow: { firstTextMs: change.follow ?? (c ? 10 : 100), cached: change.cached ?? 90, prompt: 100 } } });
    }
    return verdict(samples, identical).passed;
  }
  assert(assess());
  assert(!assess({}, false));
  for (const change of [{ memory: 161 }, { initial: 105 }, { replay: 15 }, { follow: 11 }, { cached: 89 }]) assert(!assess(change));
});
