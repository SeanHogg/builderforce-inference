// Independent, same-machine A/B for the last-snapshot fast path.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { roundOrder, stats } from '../../bench/engines-bench.mjs';
import { fetchModel, MODELS, sha256 } from '../../bench/models.mjs';
import { controls, sha, turns } from './fixtures.mjs';
import { run } from './measure.mjs';

const selected = [MODELS.find(m => m.name === 'qwen3'), controls[0]];
assert.equal(selected[0].sha256, 'e150ed544dfe6016930c026a93913a5e3184181ebfe6ab2223ae01dd0491784c');
const builds = ['base', 'candidate'];
const script = 'scripts/hybrid-p1/session.mjs';
const dir = 'resident-out';
const json = data => JSON.stringify(data, null, 2);
const scriptArgs = (build, model) => [script, build, resolve('models', model.file), '2k', 'on'];
const manifest = {
  base: process.env.BASE, candidate: process.env.CANDIDATE, workflow: process.env.GITHUB_SHA, run: process.env.GITHUB_RUN_ID,
  cpu: execFileSync('lscpu', { encoding: 'utf8' }), threads: Number(process.env.BFI_THREADS),
  models: selected, requests: turns('2k'), prefixCacheBudgetBytes: 2 ** 30, node: process.version,
};
const names = Object.keys(manifest.requests);

function range(xs, scale = 1) {
  assert.equal(xs.length, 7);
  assert(xs.every(x => Number.isFinite(x) && x >= 0));
  const s = stats(xs);
  const fmt = x => (x / scale).toFixed(2);
  return fmt(s.median) + ' (' + fmt(s.min) + '-' + fmt(s.max) + ')';
}

function signature(row) {
  const { requestHash, outputHash, prompt, generated, cached, finish } = row;
  return { requestHash, outputHash, prompt, generated, cached, finish };
}

function validate(samples) {
  const lines = [
    '## Native BFI CPU cache comparison', '',
    manifest.cpu.match(/Model name:\s*([^\n]+)/)[1] + ', ' + manifest.threads + ' threads. Seven alternating pairs, median (minimum-maximum).',
    'First text starts at chat submission and ends at the first nonblank content delta. Peak RSS covers the complete fresh Node process through all three turns.', '',
    '| Model | Build | Turn | Prompt | Cached | Generated | First text ms | Total ms | Session peak MiB | Load ms |',
    '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
  ];
  const mismatches = [];
  for (const model of selected) {
    const first = samples.find(s => s.model === model.name).data.answers;
    for (const build of builds) {
      const group = samples.filter(s => s.model === model.name && s.build === build);
      for (const name of names) {
        const rows = group.map(s => s.data.answers[name]);
        for (const [i, r] of rows.entries()) {
          assert.equal(r.requestHash, sha(manifest.requests[name]));
          assert(r.prompt >= 1900 && r.prompt <= 2200);
          if (name === 'initial') assert.equal(r.cached, 0);
          if (name === 'replay') assert(r.cached >= 1900);
          if (name === 'follow' && model.name === 'qwen3') assert(r.cached >= 1900);
          if (name === 'replay' && r.outputHash !== group[i].data.answers.initial.outputHash) mismatches.push([model.name, build, i + 1, 'replay']);
          if (json(signature(r)) !== json(signature(first[name]))) mismatches.push([model.name, build, i + 1, name]);
        }
        const { prompt, cached, generated } = rows[0];
        lines.push('| ' + [model.name, build, name, prompt, cached, generated, range(rows.map(r => r.firstTextMs)),
          range(rows.map(r => r.totalMs)), name === 'initial' ? range(group.map(r => r.data.peakBytes), 2 ** 20) : '-',
          name === 'initial' ? range(group.map(r => r.data.loadMs)) : '-'].join(' | ') + ' |');
      }
    }
  }
  lines.push('', mismatches.length ? 'Mismatches ' + json(mismatches) : 'Identical request hashes, response hashes, finish reasons, usage and cache counts across builds.');
  writeFileSync(dir + '/summary.md', lines.join('\n') + '\n');
  assert.deepEqual(mismatches, []);
}

async function time() {
  const samples = [];
  mkdirSync(dir);
  const hashes = {};
  for (const build of builds) {
    assert.equal(execFileSync('git', ['-C', build, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(), manifest[build]);
    hashes[build] = await sha256(build + '/target/release/p1.node');
  }
  writeFileSync(dir + '/manifest.json', json({ ...manifest, hashes }));
  for (let round = 1; round <= 7; round++) {
    for (const model of selected) for (const build of roundOrder(builds, round)) {
      const { raw, load } = await run(process.execPath, scriptArgs(build, model));
      const row = { model: model.name, round, build, load, data: JSON.parse(raw) };
      console.log(round, model.name, build, row.data.answers.replay.firstTextMs);
      appendFileSync(dir + '/samples.jsonl', JSON.stringify(row) + '\n');
      samples.push(row);
    }
  }
  validate(samples);
}

// Apply only in disposable CI checkouts after timing. Compare every bit supplied to the
// sampler on both builds. Separate marker file proves which turns used the fast path.
function instrument() {
  for (const build of builds) {
    function inject(path, before, extra) {
      const file = build + '/crates/bfi-engine/src/' + path;
      const src = readFileSync(file, 'utf8');
      assert.equal(src.split(before).length, 2);
      writeFileSync(file, src.replace(before, extra + '\n' + before));
    }
    inject('chat/decode.rs', '        let (step, chunks) = turn.step(&logits, tok, pieces)', [
      '        if let Some(file) = std::env::var_os("P1_TRACE") {',
      '            use std::io::Write;',
      '            assert!(!logits.is_empty() && logits.iter().all(|x| x.is_finite()));',
      '            let mut out = std::fs::OpenOptions::new().create(true).append(true).open(file).unwrap();',
      '            let bytes: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();',
      '            out.write_all(&bytes).unwrap();',
      '        }',
    ].join('\n'));
    if (build === 'candidate') inject('chat.rs', '    let (mut reused, cached_logits) = if let Some((n, logits)) = resident {',
      '    if resident.is_some() { std::fs::write(std::env::var_os("P1_LIVE").unwrap(), b"hit").unwrap(); }');
  }
}

function verify() {
  const timed = readFileSync(dir + '/samples.jsonl', 'utf8').trim().split('\n').map(JSON.parse);
  const traces = [];
  for (const model of selected) for (const build of builds) {
    const root = resolve(process.env.RUNNER_TEMP, model.name + '-' + build);
    const data = JSON.parse(execFileSync(process.execPath, scriptArgs(build, model), {
      encoding: 'utf8', timeout: 600_000, env: { ...process.env, P1_TEMP: root },
    }));
    const original = timed.find(s => s.build === build && s.model === model.name);
    for (const name of names) {
      const r = data.answers[name];
      assert.deepEqual(signature(r), signature(original.data.answers[name]));
      traces.push({ model: model.name, build, turn: name, hash: r.traceHash, bytes: r.traceBytes, live: r.live });
    }
  }
  writeFileSync(dir + '/bits.json', json(traces));
  for (const r of traces.filter(t => t.build === 'candidate')) {
    const base = traces.find(t => t.model === r.model && t.build === 'base' && t.turn === r.turn);
    assert.equal(r.hash, base.hash, r.model + ' ' + r.turn + ' logit bits differ');
    if (r.model === 'qwen3' && r.turn !== 'initial') assert(r.live, r.turn + ' bypassed the live path');
  }
  appendFileSync(dir + '/summary.md', '\nAll sampler logit bytes matched across builds in a separate instrumented session.\n');
}

const action = process.argv[2];
if (action === 'models') {
  mkdirSync('models');
  for (const model of selected) await fetchModel(model, resolve('models'));
} else if (action === 'time') await time();
else if (action === 'instrument') instrument();
else if (action === 'verify') verify();
else throw Error('unknown phase');
