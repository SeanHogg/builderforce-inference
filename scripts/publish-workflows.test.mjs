// Only the publish job of a package workflow can publish, and it runs on main alone.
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
}
