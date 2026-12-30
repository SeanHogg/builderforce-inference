// No before/after ratio is defined for an architecture the baseline cannot execute.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { stats } from '../../bench/engines-bench.mjs';
import { sha256 } from '../../bench/models.mjs';
import { contexts, mamba } from './fixtures.mjs';
import { measure } from './measure.mjs';

const revision = execFileSync('git', ['-C', 'candidate', 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
assert.equal(revision, process.env.CANDIDATE);
const path = resolve('models', mamba.file);
assert.equal(await sha256(path), mamba.sha256);
const manifest = {
  run: process.env.GITHUB_RUN_ID, workflow: process.env.GITHUB_SHA, revision, fixture: mamba,
  binary: await sha256('candidate/target/release/bfi'), rounds: 7, threads: Number(process.env.BFI_THREADS),
  lscpu: execFileSync('lscpu', { encoding: 'utf8' }), arch: process.arch,
};
const dir = 'mamba-out/';
mkdirSync(dir);
writeFileSync(dir + 'manifest.json', JSON.stringify(manifest, null, 2));

const sessions = [];
const fixed = [];
for (let round = 1; round <= manifest.rounds; round++) {
  for (const context of contexts) {
    const row = { round, context, ...await measure('candidate', path, context, 'cli') };
    assert(row.firstTokenMs > 0 && Number.isFinite(row.firstTokenMs));
    sessions.push(row);
    appendFileSync(dir + 'samples.jsonl', JSON.stringify(row) + '\n');
  }
  const row = { round, context: 'fixed', ...await measure('candidate', path, 'short', 'fixed') };
  fixed.push(row.rate);
  appendFileSync(dir + 'samples.jsonl', JSON.stringify(row) + '\n');
}
function range(xs, divisor = 1) {
  assert(xs.length === manifest.rounds && xs.every(x => x > 0 && Number.isFinite(x)));
  const { min, median, max } = stats(xs);
  const format = x => (x / divisor).toFixed(2);
  return format(median) + ' (' + format(min) + '-' + format(max) + ')';
}
const lines = [
  '## Mamba 130M F16 standalone CPU CLI', '',
  manifest.lscpu.match(/Model name:\s*([^\n]+)/)[1] + ', ' + manifest.threads + ' threads. Candidate ' + revision + '.',
  'Seven fresh processes per setting. The table shows median (minimum-maximum). No baseline speedup applies to a newly supported architecture. Do not compare rates against different weights.',
  'First token and greedy decode are for the separate short input Hi. Peak RSS covers load and both prompts. Retained bytes include resident weights and prefix cache. The operating system file cache is uncontrolled.',
  'Fixed-token decode from an empty cache, 64 steps without sampling, measured separately at ' + range(fixed) + ' tokens/s.', '',
  '| Setting | Actual tokens | Prompt t/s | Greedy tokens | Greedy t/s | First token ms | Load ms | Peak RSS MiB | Retained MiB |',
  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
];
assert.equal(new Set(sessions.map(r => r.outputHash)).size, 1, 'same Hi input must yield identical greedy text');
assert.equal(new Set(sessions.map(r => r.completionTokens)).size, 1);
for (const context of contexts) {
  const rows = sessions.filter(r => r.context === context);
  const col = (key, scale) => range(rows.map(r => r[key]), scale);
  assert.equal(new Set(rows.map(r => r.ppPromptTokens)).size, 1);
  lines.push('| ' + [context, rows[0].ppPromptTokens, col('ppTokensPerSec'), rows[0].completionTokens,
    rows[0].completionTokens === 64 ? col('tgTokensPerSec') : 'short', col('firstTokenMs'), col('loadMs'),
    col('peakMemoryBytes', 2 ** 20), col('residentBytes', 2 ** 20)].join(' | ') + ' |');
}
writeFileSync(dir + 'summary.md', lines.join('\n') + '\n');
