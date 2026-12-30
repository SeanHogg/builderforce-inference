// Three public synthetic checks. Keep answers outside the timing paths.
import assert from 'node:assert/strict';
import { createReadStream, mkdirSync, statSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { Readable } from 'node:stream';
import { fileURLToPath } from 'node:url';
import { controls, sha } from './fixtures.mjs';

export const tasks = [
  {
    tag: 'config-recall',
    prompt: 'A BuilderForce project has these settings. runtime.port=7319, web.port=4400, retries=3, api.port=9150, timeout_ms=5000. What is runtime.port? Output only the digits.',
    expected: '7319',
  },
  {
    tag: 'code-edit',
    prompt: 'Edit the JavaScript expression Math.max(used, limit) to return the smaller value. Change only max. Output only the edited expression, with no semicolon or formatting.',
    expected: 'Math.min(used, limit)',
  },
  {
    tag: 'output-constraint',
    prompt: 'For a BuilderForce build check, reply with exactly one lowercase word. If the result passed, write green. Otherwise write red. The result passed.',
    expected: 'green',
  },
];
export function score(task, raw) {
  assert.equal(typeof raw, 'string');
  return raw.trim() === task.expected;
}

async function evaluate(build, model) {
  const { BfiEngine } = createRequire(import.meta.url)(resolve(build, 'crates/bfi-node/index.js'))
    .loadBfiNode(resolve(build, 'target/release/p1.node'));
  const engine = await BfiEngine.create({ backend: 'cpu' });
  try {
    const path = resolve('models', model.file);
    await engine.load(Readable.toWeb(createReadStream(path)), statSync(path).size, undefined, { prefixCacheBudgetBytes: 0 });
    assert.equal(engine.backend, 'cpu');
    const rows = [];
    for (const task of tasks) {
      const body = { stream: false, max_tokens: 128, temperature: 0, messages: [{ role: 'user', content: task.prompt }] };
      const reply = JSON.parse(await engine.chat(JSON.stringify(body), () => {}));
      assert.equal(reply.reusedPrefixTokens, 0);
      assert(!reply.prefixCacheError);
      const { message, finish_reason: finish } = reply.choices[0];
      const raw = message.content;
      rows.push({ ...task, raw, correct: score(task, raw), finish, usage: reply.usage });
    }
    return { build, revision: process.env[build.toUpperCase()], model, rows };
  } finally { engine.dispose(); }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  mkdirSync('p1-out', { recursive: true });
  const results = [];
  const lines = ['## Three public smoke checks', '', 'Exact after trimming outer whitespace only. These three checks cannot establish general quality.', '',
    '| Build | Model | Config recall | Code edit | Output constraint |', '| --- | --- | --- | --- | --- |'];
  for (const model of controls) {
    for (const build of process.env.CANDIDATE ? ['base', 'candidate'] : ['base']) {
      const result = await evaluate(build, model);
      results.push(result);
      lines.push('| ' + [build, model.name, ...result.rows.map(r => r.correct ? 'pass' : 'miss')].join(' | ') + ' |');
      writeFileSync('p1-out/quality.json', JSON.stringify({ taskHash: sha(JSON.stringify(tasks)), results }, null, 2));
    }
  }
  writeFileSync('p1-out/quality.md', lines.join('\n') + '\n');
}
