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
    assert.deepEqual(Object.keys(jobs).sort(), [build, 'detect', 'publish'].sort());
    assert.equal(jobKey(jobs.publish, 'if'), MAIN_ONLY);
    assert.equal(jobKey(jobs.publish, 'needs'), build);
    assert.match(jobs.publish, PUBLISHES);
    assert.equal(jobKey(jobs[build], 'needs'), 'detect');
    assert.equal(jobKey(jobs[build], 'if'), "github.event_name == 'workflow_dispatch' || github.ref != 'refs/heads/main' || needs.detect.outputs.build == 'true'");
    assert.doesNotMatch(jobs[build], PUBLISHES);
    assert.match(head, /^permissions:\s*\n {2}contents: read\s*$/m);
    assert.doesNotMatch(head, /write/);
    assert.match(head, /^ {2}workflow_dispatch:/m);
  });

  test(`regression: ${file} checks every main push with read-only permissions and no install`, () => {
    const { head, jobs } = parse(file);
    const host = file.replace('.yml', '');
    const args = 'crates/' + host + ' ' + host + '-v';
    assert.ok(head.includes(host === 'bfi-web' ? "branches: [main, 'bench/bfi-web-*']" : 'branches: [main]'));
    assert.doesNotMatch(head, /paths(-ignore)?:|branches-ignore:/);
    assert.match(head, /cancel-in-progress: false/);
    assert.doesNotMatch(jobs.detect, PUBLISHES);
    assert.doesNotMatch(jobs.detect, /permissions:|secrets\.|install|cargo|rust-toolchain/);
    assert.equal(releases(jobs.detect), false);
    assert.deepEqual(unknownActions(jobs.detect), []);
    assert.ok(jobs.detect.includes('build: ${{ steps.detect.outputs.build }}'));
    assert.ok(jobs.detect.includes('run: node --test scripts/npm-publish.test.mjs scripts/publish-workflows.test.mjs'));
    assert.ok(jobs.detect.includes("- if: github.event_name == 'push' && github.ref == 'refs/heads/main'\n        id: detect\n        run: node scripts/npm-detect.mjs " + args));
    assert.ok(jobs.publish.includes('run: node scripts/npm-publish.mjs ' + args));
    assert.match(jobs.publish, /id-token: write/);
    assert.match(jobs.publish, /contents: write/);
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

/** Every action these workflows may use. None can publish; a new one is added here after a look at what it does. */
const KNOWN_ACTIONS = [
  'actions/checkout', 'actions/download-artifact', 'actions/setup-node', 'actions/upload-artifact', 'dtolnay/rust-toolchain',
  'Swatinem/rust-cache', './.github/actions/crate-notices', './.github/actions/macos-signing', './.github/actions/windows-signing',
];
const unknownActions = (text) => [...text.matchAll(/^\s*(?:- )?uses: *['"]?([^\s'"@]+)/gm)].map((m) => m[1]).filter((action) => !KNOWN_ACTIONS.includes(action));

/** What a `gh` command may be without a guard: one that only reads. */
const GH_READS = /^gh (release (view|download|list)\b|api\b(?!.*\s(-X|--method|-f|-F|--field|--raw-field|--input)\b))/;
/** `curl` posts this query to search the Marketplace; it changes nothing. */
const CURL_READS = /marketplace\.visualstudio\.com\/_apis\/public\/gallery\/extensionquery/;
const CURL_WRITES = /\bcurl\b.*\s(-X|--request|-d|--data\S*|--json|-F|--form|-T|--upload-file)\b/;
const PUBLISH_COMMAND = /\bgit\b.*\s(push|send-pack)\b|\b(npm|pnpm|yarn|cargo|vsce|ovsx)\s.*\bpublish\b|npm-publish\.mjs/;

/** Whether a step (or a job's text) has a command that can publish, tag or change a release. */
function releases(text) {
  const lines = text.replace(/\\\n\s*/g, ' ').split('\n').filter((line) => !/^\s*(?:- )?name:/.test(line));
  return lines.some((line) => PUBLISH_COMMAND.test(line)
    || (CURL_WRITES.test(line) && !CURL_READS.test(line))
    || (line.match(/\bgh [a-z].*?(?=\bgh [a-z]|$)/g) ?? []).some((command) => !GH_READS.test(command)));
}

test('regression: every way to publish counts as one, and an unknown action is refused', () => {
  // regression: only `gh release create|upload|edit` was known, so each of these passed without a guard.
  for (const command of [
    'gh release create v1', 'gh release upload v1 a', 'gh release edit v1', 'gh release delete v1', 'gh workflow run x.yml',
    'gh api -X POST repos/a/b/releases', 'gh api repos/a/b/releases \\\n            -f tag_name=v1', 'x=$(gh release view v1); gh release delete v1',
    'git push origin v1', 'git -C dist push --tags', 'npm publish', 'npm --prefix x publish', 'cargo publish -p a', 'node scripts/npm-publish.mjs x',
    'curl -X POST https://api.github.com/repos/a/b/releases', 'curl https://uploads.github.com/x --data-binary @a',
  ]) assert.ok(releases(`- run: ${command}\n`), command);
  for (const command of [
    'gh release view v1 --json isDraft', 'gh release download v1', 'gh api "repos/a/b/compare/x...y" --jq .status', 'curl -fsSL https://x/a -o a',
    'npm --prefix x run package', 'node --test scripts/npm-publish.test.mjs', 'git rev-parse HEAD',
  ]) assert.equal(releases(`- run: ${command}\n`), false, command);
  assert.deepEqual(unknownActions('      - uses: actions/checkout@v4\n      - uses: softprops/action-gh-release@v2\n        uses: "a/b@v1"\n'), ['softprops/action-gh-release', 'a/b']);
});

test('the actions of this repository publish nothing', () => {
  for (const action of KNOWN_ACTIONS.filter((name) => name.startsWith('./'))) {
    const text = readFileSync(new URL(`../${action.slice(2)}/action.yml`, import.meta.url), 'utf8').replaceAll('\r\n', '\n').replace(/(^|\s)#.*$/gm, '');
    assert.equal(releases(text), false, action);
    assert.deepEqual(unknownActions(text), [], action);
  }
});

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
    assert.deepEqual(Object.keys(jobs).filter((name) => releases(jobs[name])), releasing);
    for (const name of Object.keys(jobs)) assert.deepEqual(unknownActions(jobs[name]), [], name);
    for (const name of releasing) assert.ok(held(name), name);
    assert.equal(jobKey(jobs[gate], 'if'), undefined);
  });

  test(`regression: every step of ${file} that changes the release is skipped in a dry run`, () => {
    // regression: only the review saw that a lost condition would release from a dry run.
    const { jobs } = parse(file);
    for (const name of releasing) {
      if (conditions[name]?.includes(`&& !inputs.${dry} &&`)) continue;
      for (const step of stepsOf(jobs[name]).filter(releases)) {
        assert.equal(stepIf(step), `\${{ !inputs.${dry} }}`, `${name}: ${step.split('\n')[0]}`);
      }
    }
  });
}

test('regression: the CLI draft explains refused and folded prompts and matches the package versions', () => {
  const read = (path) => readFileSync(new URL('../' + path, import.meta.url), 'utf8');
  const version = read('Cargo.toml').match(/^version = "([^"]+)"/m)[1];
  for (const host of ['bfi-node', 'bfi-web']) assert.equal(JSON.parse(read('crates/' + host + '/package.json')).version, version);
  const { jobs } = parse('release.yml');
  assert.match(jobs.tag, /--notes-file docs\/cli-release\.md/);
  assert.match(jobs.tag, /--json isDraft,name,targetCommitish,body/);
  assert.ok(jobs.tag.includes('.targetCommitish == $sha and (.body | clean) == ($notes | clean)'));
  const notes = read('docs/cli-release.md');
  assert.ok(notes.startsWith('# bfi CLI ' + version));
  assert.match(notes, /HTTP 400 with `prompt_refused`/);
  assert.match(notes, /"prompt_folded": true/);
});

test('regression: every workspace package in Cargo.lock matches the CLI release version', () => {
  const manifest = readFileSync(new URL('../Cargo.toml', import.meta.url), 'utf8');
  const lock = readFileSync(new URL('../Cargo.lock', import.meta.url), 'utf8').replaceAll('\r', '');
  const version = manifest.match(/^\[workspace\.package\]\s+version = "([^"]+)"/m)[1];
  const members = manifest.match(/^members = \[([^\]]+)\]/m)[1];
  const expected = [...members.matchAll(/"crates\/([^"]+)"/g)].map(([, name]) => [name, version]);
  const local = lock.split('[[package]]\n').slice(1)
    .filter(section => !/^source = /m.test(section))
    .map(section => [/^name = "([^"]+)"/m.exec(section)[1], /^version = "([^"]+)"/m.exec(section)[1]]);
  assert.ok(expected.length > 0);
  assert.deepEqual(local.sort(), expected.sort());
});
