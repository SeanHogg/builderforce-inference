// Tests of the retrieval pipeline with in-memory embedding and search doubles. No model required.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { run } from './embed-retrieval.mjs';
import { CHUNKS, LISTS, QUERIES } from './embed-verdict.mjs';

function fixture(t) {
  const out = mkdtempSync(join(tmpdir(), 'retrieval-'));
  t.after(() => rmSync(out, { recursive: true, force: true }));
  const chunks = Array(CHUNKS).fill({ text: 'document' });
  const queries = Array(QUERIES).fill({ query: 'question' });
  writeFileSync(join(out, 'set.json'), JSON.stringify({ chunks, queries }));
  const read = (file) => readFileSync(join(out, file), 'utf8');
  return { o: { out, quality: out }, report: () => read('results.md'), cosines: () => JSON.parse(read('cosines.json')) };
}

const vector = [1, ...Array(1023).fill(0)];
const embed = async (_options, _model, texts) => {
  const rows = texts.map(() => ({ vector, ms: 1, ids: [1] }));
  return { 'llama.cpp': rows, bfi: rows };
};

test('regression: fail before embedding an incomplete set', async (t) => {
  const { o, report } = fixture(t);
  writeFileSync(join(o.out, 'set.json'), '{}');
  await assert.rejects(run(o, { embed: assert.fail }), /no list of chunks/);
  assert.match(report(), /FAIL/);
});

test('regression: the first measurements survive a failure at two threads', async (t) => {
  const { o, report, cosines } = fixture(t);
  await assert.rejects(run(o, {
    embed: async (...args) => {
      if (args[0].threads === 2) throw new Error('stopped');
      return embed(...args);
    },
  }), /stopped/);
  assert.match(report(), /4 threads, bfi/);
  assert.match(report(), /FAIL/);
  assert.equal(cosines().length, CHUNKS + QUERIES * 2);
});

test('regression: search cannot pass on stale or absent ranks, and a failure leaves its evidence', async (t) => {
  const { o, report, cosines } = fixture(t);
  const ranks = Object.fromEntries(LISTS.map((key) => [key, Array(QUERIES).fill(0)]));
  const spawn = async (_tool, args) => {
    assert.deepEqual(args.slice(4, -1).map((arg) => arg.split('=')[0]).sort(), LISTS.slice(1, 5).sort());
    writeFileSync(args.at(-1), JSON.stringify(ranks));
    return { code: 0 };
  };
  await run(o, { embed, spawn });
  assert.match(report(), /PASS/);
  await assert.rejects(run(o, { embed, spawn: async () => ({ code: 0 }) }), /ENOENT/);
  delete ranks.keyword;
  await assert.rejects(run(o, { embed, spawn }), /keyword: absent/);
  assert.match(report(), /FAIL/);
  assert.doesNotMatch(report(), /PASS/);
  assert.match(report(), /2 threads, bfi/);
  assert.equal(cosines().length, CHUNKS + QUERIES * 2);
});

test('regression: CI checks the quality archive before extracting the tool and uses the parity token limit', () => {
  const workflow = readFileSync(new URL('../.github/workflows/embed-retrieval.yml', import.meta.url), 'utf8');
  assert.match(workflow, /artifacts\/17879555235\/zip[\s\S]*?3182b6251926d6d2c6c7a9834681dae158d5301f870638f2d22048cbffcd8cda  quality\.zip" \| sha256sum -c --strict\s+unzip -q quality\.zip -d quality\s+chmod \+x quality\/tool/);
  assert.match(workflow, /import \{ INPUT_LIMIT \} from '\.\/bench\/embed-parity\.mjs'; console\.log\(INPUT_LIMIT\)[\s\S]*?embed-cut\.py tokenizer\.json quality\/all\.json "\$LIMIT"/);
});
