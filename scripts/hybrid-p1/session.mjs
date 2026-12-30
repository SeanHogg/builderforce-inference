// One model, one process, one cache budget. The same three JSON strings run with both budgets.
import assert from 'node:assert/strict';
import { createReadStream, statSync, existsSync, readFileSync, unlinkSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { Readable } from 'node:stream';
import { fileURLToPath } from 'node:url';
import { sha, turns } from './fixtures.mjs';

export async function chat(engine, json) {
  let text = '', firstTextMs;
  const start = performance.now();
  const reply = JSON.parse(await engine.chat(json, raw => {
    const delta = JSON.parse(raw).choices?.[0]?.delta?.content;
    if (typeof delta !== 'string') return;
    if (firstTextMs === undefined && delta.trim()) firstTextMs = performance.now() - start;
    text += delta;
  }));
  const totalMs = performance.now() - start;
  assert(!reply.prefixCacheError, reply.prefixCacheError);
  assert.equal(text, reply.choices[0].message.content, 'stream differs from final content');
  assert(firstTextMs > 0 && firstTextMs <= totalMs, 'no visible text');
  const { prompt_tokens: prompt, completion_tokens: generated, prompt_tokens_details } = reply.usage;
  const cached = reply.reusedPrefixTokens;
  assert.equal(cached, prompt_tokens_details.cached_tokens);
  assert([prompt, generated, cached].every(Number.isSafeInteger));
  assert(cached >= 0 && cached <= prompt && prompt > 0 && generated > 0 && generated <= 32);
  assert(['stop', 'length'].includes(reply.choices[0].finish_reason));
  return { requestHash: sha(json), outputHash: sha(text), prompt, generated, cached,
    finish: reply.choices[0].finish_reason, firstTextMs, totalMs, endToEndTokensPerSec: 1000 * generated / totalMs };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [, , build, path, context, mode] = process.argv;
  assert(['off', 'on'].includes(mode));
  const prefixCacheBudgetBytes = mode === 'on' ? 2 ** 30 : 0;
  const { BfiEngine } = createRequire(import.meta.url)(resolve(build, 'crates/bfi-node/index.js'))
    .loadBfiNode(resolve(build, 'target/release/p1.node'));
  const engine = await BfiEngine.create({ backend: 'cpu' });
  try {
    const start = performance.now();
    await engine.load(Readable.toWeb(createReadStream(path)), statSync(path).size, () => {}, { prefixCacheBudgetBytes });
    const loadMs = performance.now() - start;
    assert.equal(engine.backend, 'cpu');
    const answers = {};
    for (const [name, json] of Object.entries(turns(context))) {
      const root = process.env.P1_TEMP;
      if (root) {
        process.env.P1_TRACE = root + '-' + name + '.raw';
        process.env.P1_LIVE = root + '-' + name + '.live';
      }
      const row = answers[name] = await chat(engine, json);
      if (root) {
        const bytes = readFileSync(process.env.P1_TRACE);
        assert(bytes.length >= row.generated * 4);
        row.traceBytes = bytes.length;
        row.traceHash = sha(bytes);
        row.live = existsSync(process.env.P1_LIVE);
        unlinkSync(process.env.P1_TRACE);
      }
    }
    const peakBytes = process.resourceUsage().maxRSS * 1024;
    console.log(JSON.stringify({ loadMs, peakBytes, prefixCacheBudgetBytes, answers }));
  } finally { engine.dispose(); }
}
