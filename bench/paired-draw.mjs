#!/usr/bin/env node
// May this job time the AMX build? A draw is used once a run has uploaded `amx-rule-started`, which the
// workflow does right before the first timing; at most DRAWS are ever used (docs/bench/amx-prefill-rule.md).
// It looks at the artifacts of the whole repository, so a new push or a re-run finds the earlier draws.
//
// Usage, in .github/workflows/amx-rule.yml with GH_TOKEN set: node bench/paired-draw.mjs
// Prints the answer and appends DRAW=1 to GITHUB_ENV for a yes. Exits 1 on a refusal, and on any lookup
// that fails.
import { execFileSync } from 'node:child_process';
import { appendFileSync, mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { decide } from './paired-rule.mjs';

export const DRAWS = 2;
export const STARTED = 'amx-rule-started';
export const RESULT = 'amx-rule';

/// `{ answer, reason }`: 'draw'; 'stop' when this very run has drawn already (its later jobs have nothing
/// to do); or 'refuse'. `started` are the ids of the runs that used a draw, `runsOf(id)` the recorded
/// timings of one, or null.
export function mayDraw({ runId, attempt, started, runsOf }) {
  const refuse = (reason) => ({ answer: 'refuse', reason });
  if (attempt !== 1) return refuse(`attempt ${attempt}: a re-run is not a draw, push the reviewed commit`);
  if (started.includes(runId)) return { answer: 'stop', reason: 'an earlier job of this run has drawn' };
  if (started.length >= DRAWS) return refuse(`${started.length} draws are used: ${started.join(', ')}`);
  if (!started.length) return { answer: 'draw', reason: 'the first draw' };
  const runs = runsOf(started[0]);
  if (!runs?.length) return refuse(`run ${started[0]} used a draw and left no timings; read its log`);
  const { verdict, reason } = decide(runs);
  if (!['undecided', 'invalid', 'none'].includes(verdict)) return refuse(`run ${started[0]} decided: ${verdict}, ${reason}`);
  return { answer: 'draw', reason: `the second and last draw: run ${started[0]} ended '${verdict}', ${reason}` };
}

/// The runs that hold an artifact, each once. Throws on an answer that is not GitHub's list.
export function runIds(artifacts) {
  return [...new Set(artifacts.map((a) => {
    if (!Number.isInteger(a?.workflow_run?.id)) throw new Error(`an artifact without a run: ${JSON.stringify(a)}`);
    return a.workflow_run.id;
  }))];
}

function main() {
  const { GITHUB_REPOSITORY: repo, GITHUB_RUN_ID, GITHUB_RUN_ATTEMPT, GITHUB_ENV } = process.env;
  const [runId, attempt] = [Number(GITHUB_RUN_ID), Number(GITHUB_RUN_ATTEMPT)];
  if (!repo || !GITHUB_ENV || !(runId > 0) || !(attempt > 0)) throw new Error('not in a GitHub Actions job');
  const gh = (args) => execFileSync('gh', args, { encoding: 'utf8', maxBuffer: 1 << 28 });
  const holding = (name) => {
    const page = JSON.parse(gh(['api', `repos/${repo}/actions/artifacts?name=${name}&per_page=100`]));
    if (!Array.isArray(page.artifacts) || page.artifacts.length !== page.total_count) throw new Error(`an incomplete list of ${name}`);
    return runIds(page.artifacts);
  };
  const [started, results] = [holding(STARTED), holding(RESULT)];
  // A result without its marker is a draw too.
  const used = [...new Set([...started, ...results])];
  const runsOf = (id) => {
    if (!results.includes(id)) return null;
    const dir = mkdtempSync(join(tmpdir(), 'draw-'));
    gh(['run', 'download', String(id), '-R', repo, '-n', RESULT, '-D', dir]);
    return JSON.parse(readFileSync(join(dir, 'runs.json'), 'utf8')).runs;
  };
  const { answer, reason } = mayDraw({ runId, attempt, started: used, runsOf });
  console.log(`${answer}: ${reason}`);
  if (answer === 'draw') appendFileSync(GITHUB_ENV, 'DRAW=1\n');
  if (answer === 'refuse') process.exitCode = 1;
}

if (process.argv[1]?.endsWith('paired-draw.mjs')) main();
