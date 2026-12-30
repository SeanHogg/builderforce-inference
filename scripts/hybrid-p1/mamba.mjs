// Mamba-130M is already F16. Quantized referenceRun correctly refuses an all-float file.
// Demand exact token equality and publish teacher-forced log-probability errors separately.
import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { bfiRun, compareRun } from '../../bench/arch-parity.mjs';
import { contextFor, promptsFor } from '../../bench/parity-prompts.mjs';
import { candidatesOf, forcedLookup, logprobDiff } from '../../bench/parity-verdict.mjs';
import { llamaRuns } from '../../bench/parity-llama.mjs';
import { mamba } from './fixtures.mjs';

const prompts = promptsFor(['prose', 'code', 'multibyte']);
const [, , server, bfi] = process.argv;
const config = { server, bfi, threads: Number(process.env.BFI_THREADS), n: 32, context: contextFor(prompts) };
const file = resolve('models', mamba.file);
const references = await llamaRuns(config, file, prompts);
assert.equal(references.length, prompts.length);
mkdirSync('parity-out', { recursive: true });
const rows = [];
for (const ref of references) {
  const own = await bfiRun(config, file, ref);
  const { tokenizerEqual, generatedEqual, divergesAt } = compareRun('mamba/' + ref.name, ref, own);
  const asked = candidatesOf(ref.steps);
  const error = logprobDiff(asked, forcedLookup(own.forced, asked));
  const row = { name: ref.name, tokenizerEqual, generatedEqual, divergesAt, error };
  console.log(JSON.stringify(row));
  rows.push({ ...row, ref, own });
  writeFileSync('parity-out/mamba.json', JSON.stringify({ fixture: mamba, rows }));
}
assert(rows.every(r => r.generatedEqual && r.tokenizerEqual && r.error.compared >= config.n && r.error.missing === 0));
