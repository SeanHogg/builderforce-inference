import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { roundOrder, stats } from '../../bench/engines-bench.mjs';
import { fetchModel, sha256 } from '../../bench/models.mjs';
import { controls, sha, turns } from './fixtures.mjs';
import { verdict } from './checkpoint-rule.mjs';
import { run } from './measure.mjs';

const model = controls.find(m => m.name === 'qwen35');
const builds = ['base', 'candidate'];
const requests = turns('2k');
const file = resolve('models', model.file);
const out = 'recurrent-out/';

function instrument(build) {
  const path = build + '/crates/bfi-engine/src/chat.rs';
  const source = readFileSync(path, 'utf8');
  const afterPrompt = '    turn.set_cached_tokens(reused);';
  const afterDecode = '    let completion = with_reuse(&turn.completion_json(), reused);';
  for (const marker of [afterPrompt, afterDecode]) assert.equal(source.split(marker).length, 2);
  // Preserve the exact prompt length without copying rows. Serialize only after generation.
  writeFileSync(path, source.replace(afterPrompt, afterPrompt + '\n    let p1_len = ids.len();')
    .replace(afterDecode, afterDecode + '\n    let completion = with_field(&completion, "p1Ids", serde_json::json!([&held[..p1_len], turn.generated()]));'));
}

function range(xs, divisor = 1) {
  assert.equal(xs.length, 3);
  assert(xs.every(x => Number.isFinite(x) && x >= 0));
  const { min, median, max } = stats(xs);
  const f = x => (x / divisor).toFixed(2);
  return f(median) + ' (' + f(min) + '-' + f(max) + ')';
}

async function measure() {
  process.env.P1_IDS = '1';
  mkdirSync(out);
  const binaries = {};
  for (const build of builds) {
    const git = execFileSync('git', ['-C', build, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
    assert.equal(git, process.env[build.toUpperCase()]);
    binaries[build] = { git, binary: await sha256(build + '/target/release/p1.node'),
      instrumented: await sha256(build + '/crates/bfi-engine/src/chat.rs') };
  }
  const manifest = {
    workflow: process.env.GITHUB_SHA, run: process.env.GITHUB_RUN_ID, arch: process.arch, model, requests, binaries,
    threads: Number(process.env.BFI_THREADS), lscpu: execFileSync('lscpu', { encoding: 'utf8' }), node: process.version,
  };
  writeFileSync(out + 'manifest.json', JSON.stringify(manifest, null, 2));
  const samples = [];
  for (let round = 1; round <= 3; round++) {
    for (const build of roundOrder(builds, round)) {
      const { load, raw } = await run(process.execPath, ['scripts/hybrid-p1/session.mjs', build, file, '2k', 'on']);
      const row = { build, round, load, ...JSON.parse(raw) };
      samples.push(row);
      appendFileSync(out + 'samples.jsonl', JSON.stringify(row) + '\n');
      console.log(build, round, row.answers.follow.cached, row.answers.follow.firstTextMs);
    }
  }
  const lines = ['## Recurrent checkpoint on Qwen3.5 0.8B Q8_0', '',
    manifest.lscpu.match(/Model name:\s*([^\n]+)/)[1] + ', ' + manifest.threads + ' CPU threads. Three alternating pairs. Medians (minimum-maximum) within this job.',
    'Prefix caching was enabled with a 1 GiB limit. Timings include identical post-decode token export on both builds. First text uses the first nonblank streamed content. Peak RSS covers the full Node process and all three turns.', '',
    '| Build | Turn | Prompt | Cached | Generated | First text ms | Total ms | Peak RSS MiB | Load ms |',
    '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'];
  const errors = [];
  for (const build of builds) {
    const group = samples.filter(s => s.build === build);
    for (const name of Object.keys(requests)) {
      const rows = group.map(s => s.answers[name]);
      const ref = samples[0].answers[name === 'replay' ? 'initial' : name];
      for (const row of rows) {
        assert.equal(row.requestHash, sha(requests[name]));
        assert(row.prompt >= 1900 && row.prompt <= 2200);
        if (name === 'initial') assert.equal(row.cached, 0);
        if (name === 'replay') assert(row.cached >= 1900);
        if (JSON.stringify(row.ids) !== JSON.stringify(ref.ids) || row.outputHash !== ref.outputHash || row.finish !== ref.finish) {
          errors.push(build + ' ' + name + ' changed IDs, answer or finish reason');
        }
      }
      const metrics = key => range(rows.map(r => r[key]));
      const first = name === 'initial';
      lines.push('| ' + [build, name, rows[0].prompt, metrics('cached'), rows[0].generated,
        metrics('firstTextMs'), metrics('totalMs'), first ? range(group.map(s => s.peakBytes), 2 ** 20) : '-',
        first ? range(group.map(s => s.loadMs)) : '-'].join(' | ') + ' |');
    }
  }
  lines.push('', errors.length ? errors.join('\n') : 'Every prompt and generated ID, streamed answer hash and finish reason matched across builds and rounds.');
  const decision = verdict(samples, !errors.length);
  writeFileSync(out + 'decision.json', JSON.stringify(decision, null, 2));
  lines.push('', 'Require 90% cached or more on every follow-up, 90% lower median follow-up first text, identical outputs, at most 160 MiB added median peak RSS, under 5% initial and under 10 ms replay median first-text regression.',
    '', decision.passed ? '**Thresholds passed**' : '**Keep the baseline**', '', JSON.stringify(decision));
  writeFileSync(out + 'summary.md', lines.join('\n') + '\n');
  assert.deepEqual(errors, []);
}

if (process.argv[2] === 'prepare') {
  mkdirSync('models');
  await fetchModel(model, resolve('models'));
  for (const build of builds) instrument(build);
} else {
  assert.equal(process.argv[2], 'measure');
  await measure();
}
