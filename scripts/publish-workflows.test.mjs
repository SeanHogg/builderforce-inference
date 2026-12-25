// Only the publish job of a package workflow can publish, and it runs on main alone. The CLI and
// Synapse releases run on main or their own tag; any other ref gets a dry run.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const MAIN_ONLY = "github.ref == 'refs/heads/main' && (github.event_name == 'push' || github.event_name == 'workflow_dispatch')";
/** What a job needs to publish or tag. */
const PUBLISHES = /(contents|id-token): write|write-all|NPM_TOKEN|scripts\/npm-publish\.mjs|npm publish/;

/** `{ head, jobs }` of a workflow: the text above `jobs:`, and each job's text by name, comments dropped. */
function parse(file) {
  const text = readFileSync(new URL(`../.github/workflows/${file}`, import.meta.url), 'utf8')
    .replaceAll('\r\n', '\n')
    .replace(/(^|\s)#.*$/gm, '');
  const [head, body] = text.split(/^jobs:\s*$/m);
  const parts = body.split(/^ {2}([\w-]+):\s*$/m).slice(1);
  const jobs = {};
  for (let i = 0; i < parts.length; i += 2) jobs[parts[i]] = parts[i + 1];
  return { head, jobs };
}

/** A key of the job itself, not of one of its steps. */
const jobKey = (job, key) => job.match(new RegExp(`^ {4}${key}: *(.*?) *$`, 'm'))?.[1];

for (const [file, build] of [['bfi-web.yml', 'build'], ['bfi-node.yml', 'addon']]) {
  test(`regression: ${file} publishes from main only, and builds on any branch`, () => {
    // regression: bfi-web.yml was one job limited to main, so the first wasm build of an engine
    // change was the one that published.
    const { head, jobs } = parse(file);
    assert.deepEqual(Object.keys(jobs).sort(), [build, 'publish'].sort());
    assert.equal(jobKey(jobs.publish, 'if'), MAIN_ONLY);
    assert.equal(jobKey(jobs.publish, 'needs'), build);
    assert.match(jobs.publish, PUBLISHES);
    assert.equal(jobKey(jobs[build], 'if'), undefined);
    assert.doesNotMatch(jobs[build], PUBLISHES);
    assert.match(head, /^permissions:\s*\n {2}contents: read\s*$/m);
    assert.doesNotMatch(head, /write/);
    assert.match(head, /^ {2}workflow_dispatch:/m);
  });

  test(`regression: ${file} runs when a test file it runs changes`, () => {
    // regression: crate-texts.test.mjs and rust-std-notices.test.mjs were run but not in the path filter.
    const { head, jobs } = parse(file);
    const tests = Object.values(jobs).flatMap((job) => job.match(/scripts\/[\w-]+\.test\.mjs/g) ?? []);
    assert.ok(tests.length > 0);
    for (const name of tests) assert.ok(head.includes(`- '${name}'`), name);
  });
}

/** The two workflows that make a GitHub release: the input of a dry run, their tags, and the job that refuses. */
const RELEASES = [
  { file: 'release.yml', dry: 'dry_run', tag: 'bfi-v', gate: 'test', jobs: ['tag', 'publish'] },
  {
    file: 'synapse.yml', dry: 'verify_only', tag: 'synapse-v', gate: 'version', jobs: ['version', 'build', 'publish'],
    // It reports a failed build leg, so it runs then too, but never when the gate refused.
    conditions: { publish: "${{ always() && !inputs.verify_only && needs.version.result == 'success' }}" },
  },
];
const stepsOf = (job) => job.split(/^ {6}- /m).slice(1);
const stepIf = (step) => step.match(/^(?: {8})?if: *(.*?) *$/m)?.[1];
const RELEASING = /gh release (create|upload|edit)/;

for (const { file, dry, tag, gate, jobs: releasing, conditions = {} } of RELEASES) {
  test(`regression: ${file} releases from main or a ${tag}* tag only`, () => {
    // regression: a dispatch on a branch without dry_run went on to create the release; it stopped
    // only because that version was already released. synapse.yml had no guard either.
    const { jobs } = parse(file);
    const [first] = stepsOf(jobs[gate]);
    const refuses = new Function('inputs', 'github', 'startsWith', `return ${stepIf(first).match(/^"(.*)"$/)[1]}`);
    const refused = (ref, inputs) => refuses(inputs, { ref }, (text, prefix) => text.startsWith(prefix));
    assert.match(first, /^ {10}exit 1$/m);
    assert.equal(refused('refs/heads/bench/x', { [dry]: false }), true);
    assert.equal(refused('refs/heads/main-next', { [dry]: false }), true);
    assert.equal(refused('refs/tags/bfi-web-v1', { [dry]: false }), true);
    assert.equal(refused('refs/heads/bench/x', { [dry]: true }), false);
    assert.equal(refused('refs/heads/main', { [dry]: false }), false);
    assert.equal(refused(`refs/tags/${tag}1`, {}), false); // a tag push has no inputs

    // Every job that can release waits for the gate, and no condition of its own runs it regardless.
    const waits = (name) => (jobKey(jobs[name], 'needs') ?? '').match(/[\w-]+/g) ?? [];
    const held = (name) => name === gate || (jobKey(jobs[name], 'if') === conditions[name] && waits(name).some(held));
    assert.deepEqual(Object.keys(jobs).filter((name) => RELEASING.test(jobs[name])), releasing);
    for (const name of releasing) assert.ok(held(name), name);
    assert.equal(jobKey(jobs[gate], 'if'), undefined);
  });

  test(`regression: every step of ${file} that changes the release is skipped in a dry run`, () => {
    // regression: only the review saw that a lost condition would release from a dry run.
    const { jobs } = parse(file);
    for (const name of releasing) {
      if (conditions[name]?.includes(`&& !inputs.${dry} &&`)) continue;
      for (const step of stepsOf(jobs[name]).filter((text) => RELEASING.test(text))) {
        assert.equal(stepIf(step), `\${{ !inputs.${dry} }}`, `${name}: ${step.split('\n')[0]}`);
      }
    }
  });
}
