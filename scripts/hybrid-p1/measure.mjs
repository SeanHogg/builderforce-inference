import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus, release } from 'node:os';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { LOAD_LIMIT_PCT, machineBusyPct, otherBusyPct, roundOrder, spawnCapture } from '../../bench/engines-bench.mjs';
import { sha256 } from '../../bench/models.mjs';
import { contexts, controls, turns, sha } from './fixtures.mjs';
import { report } from './report.mjs';

const threads = Number(process.env.BFI_THREADS);
const builds = process.env.CANDIDATE ? ['base', 'candidate'] : ['base'];
const rounds = 7;
const read = file => readFileSync(file, 'utf8');
const output = file => resolve('p1-out', file);

function ticks(pid) {
  try {
    const times = read('/proc/stat').split('\n')[0].trim().split(/\s+/).slice(1, 9).map(Number);
    const stat = read('/proc/' + pid + '/stat');
    const fields = stat.slice(stat.lastIndexOf(')') + 2).split(' ');
    return { total: times.reduce((a, b) => a + b), idle: times[3] + times[4], child: +fields[11] + +fields[12] };
  } catch { return null; } // exited
}

async function run(exe, args) {
  const load = [];
  for (let attempt = 1; attempt <= 3; attempt++) {
    const pre = await machineBusyPct(500);
    let during = null, sampler;
    const result = await spawnCapture(exe, args, { ...process.env, BFI_TUNE_SAMPLE: '1' }, 600_000, child => {
      let last = ticks(child.pid);
      sampler = setInterval(() => {
        const next = ticks(child.pid);
        const busy = last && next && otherBusyPct(last, next);
        if (busy !== null) during = Math.max(during ?? 0, busy);
        last = next;
      }, 250);
    });
    clearInterval(sampler);
    assert.equal(result.code, 0, result.err.slice(-1500));
    const post = await machineBusyPct(500);
    assert(Number.isFinite(pre) && Number.isFinite(post));
    load.push({ pre, during, post });
    if (Math.max(pre, during ?? 0, post) <= LOAD_LIMIT_PCT) return { raw: result.out, load };
  }
  throw Error('No clean sample after three attempts: ' + JSON.stringify(load));
}

export function parseFixed(text) {
  const rate = Number(text.match(/\|\s*tg64 \(llama-bench method\)\s*\|\s*([\d.]+)\s*\|/)?.[1]);
  assert(rate > 0 && Number.isFinite(rate), 'missing fixed decode');
  return rate;
}

export async function measure(build, path, context, mode) {
  const exe = resolve(build, 'target/release/bfi');
  if (mode === 'fixed') {
    const { raw, load } = await run(exe, ['bench', path, '--pp', '16', '--tg', '64']);
    return { load, rate: parseFixed(raw) };
  }
  if (mode === 'cli') {
    const pp = context === 'short' ? '63' : '2047';
    const { raw, load } = await run(exe, ['bench', path, '--pp', pp, '--tg', '64', '--metrics-json']);
    const r = JSON.parse(raw);
    assert.equal(r.threads, threads);
    assert.equal(r.cacheHit, false);
    assert.match(r.outputHash, /^[a-f0-9]{64}$/);
    assert(Math.abs(r.ppPromptTokens - Number(pp)) <= 2);
    assert(r.completionTokens > 0 && r.completionTokens <= 64);
    assert([r.peakMemoryBytes, r.residentBytes, r.loadMs, r.ppTokensPerSec].every(n => Number.isFinite(n) && n > 0));
    return { load, ...r };
  }
  const { raw, load } = await run(process.execPath, ['scripts/hybrid-p1/session.mjs', build, path, context, mode]);
  return { load, ...JSON.parse(raw) };
}

async function main() {
  assert(Number.isSafeInteger(threads) && threads > 0 && process.platform === 'linux');
  mkdirSync('p1-out');
  const binaries = {};
  for (const build of builds) {
    const git = execFileSync('git', ['-C', build, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
    assert.equal(git, process.env[build.toUpperCase()]);
    binaries[build] = { git, cli: await sha256(build + '/target/release/bfi'), addon: await sha256(build + '/target/release/p1.node') };
  }
  const checkpoints = Object.fromEntries(contexts.map(c => [c, turns(c)]));
  const manifest = { workflow: process.env.GITHUB_SHA, run: process.env.GITHUB_RUN_ID, binaries, rounds,
    cpu: cpus()[0].model, arch: process.arch, threads, kernel: release(), node: process.version,
    lscpu: execFileSync('lscpu', { encoding: 'utf8' }), models: controls, checkpoints,
    replayHash: sha(JSON.stringify({ controls, checkpoints })) };
  writeFileSync(output('manifest.json'), JSON.stringify(manifest, null, 2));
  const samples = [];
  for (let round = 1; round <= rounds; round++) {
    for (const model of controls) {
      for (const context of contexts) {
        const modes = ['cli', ...roundOrder(['off', 'on'], round)];
        if (context === 'short') modes.push('fixed');
        for (const mode of modes) {
          for (const build of roundOrder(builds, round)) {
            console.log(round, model.name, context, mode, build);
            const result = await measure(build, resolve('models', model.file), context, mode);
            const row = { round, model: model.name, context, mode, build, result };
            appendFileSync(output('samples.jsonl'), JSON.stringify(row) + '\n');
            samples.push(row);
          }
        }
      }
    }
  }
  const { summary, errors } = report(samples, manifest);
  writeFileSync(output('summary.md'), summary);
  assert.deepEqual(errors, []);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
