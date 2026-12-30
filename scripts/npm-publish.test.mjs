import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  publishIfMissing, missingFiles, expandPlatformGlobs,
  missingFromPack, strayGitignores, publishArgs, tagTarget,
  isCommitSha, fetchCommit, resolveTagTarget, addNotices,
} from './npm-publish.mjs';
import { isPublished, isNotFound, tagName, npmView, needsBuild } from './npm-detect.mjs';
import { BFI_NOTICES, copyNotices, REPO_ROOT } from './notices.mjs';
import { STD_BEGIN, STD_END } from './rust-std-notices.mjs';

test('isPublished: exact version match only', () => {
  assert.equal(isPublished('2026.12.23\n', '2026.12.23'), true);
  assert.equal(isPublished('', '2026.12.23'), false);
  assert.equal(isPublished(undefined, '2026.12.23'), false);
  assert.equal(isPublished('2026.12.22', '2026.12.23'), false);
});

test('isNotFound: npm 404 spellings only', () => {
  assert.equal(isNotFound('npm error code E404'), true);
  assert.equal(isNotFound('npm ERR! 404 Not Found - GET https://registry.npmjs.org/@x%2fy'), true);
  assert.equal(isNotFound("'@seanhogg/x@1' is not in this registry."), false);
  assert.equal(isNotFound('npm error code ECONNRESET'), false);
  assert.equal(isNotFound('npm error code E401'), false);
  assert.equal(isNotFound(undefined), false);
});

test('tagName: prefix + version', () => {
  assert.equal(tagName('bfi-node-v', '2026.12.23'), 'bfi-node-v2026.12.23');
  assert.equal(tagName('bfi-web-v', '1.0.0'), 'bfi-web-v1.0.0');
  assert.throws(() => tagName('', '1.0.0'));
  assert.throws(() => tagName('bfi-web-v', ''));
});

test('expandPlatformGlobs: globs per platform, literals untouched', () => {
  assert.deepEqual(
    expandPlatformGlobs(['index.js', 'bfi_node.*.node'], ['a', 'b']),
    ['index.js', 'bfi_node.a.node', 'bfi_node.b.node'],
  );
});

test('missingFiles: lists absent paths', () => {
  const present = new Set(['pkg/a.js']);
  assert.deepEqual(missingFiles(['pkg/a.js', 'pkg/b.wasm'], (f) => present.has(f)), ['pkg/b.wasm']);
});

test('missingFromPack: exact files and directory entries', () => {
  const packed = ['pkg/a.js', 'pkg-threads/snippets/x/y.js'];
  assert.deepEqual(missingFromPack(['pkg/a.js', 'pkg-threads/snippets', 'pkg/b.wasm'], packed), ['pkg/b.wasm']);
  assert.deepEqual(missingFromPack(['pkg-threads/snippets'], ['pkg-threads/snippetsX/a.js']), ['pkg-threads/snippets']);
});

test('strayGitignores: one per output directory', () => {
  assert.deepEqual(strayGitignores(['pkg/a.js', 'pkg/b.js', 'pkg-threads/c.js', 'README.md']), [
    'pkg/.gitignore', 'pkg-threads/.gitignore',
  ]);
});

test('publishArgs: provenance unless NPM_PROVENANCE=false', () => {
  assert.ok(publishArgs({}).includes('--provenance'));
  assert.ok(!publishArgs({ NPM_PROVENANCE: 'false' }).includes('--provenance'));
});

test('regression: npmView returns "" on E404, throws on other failures, returns stdout on success', () => {
  const fake = (r) => () => r;
  assert.equal(npmView('@s/x@1', 'version', fake({ status: 1, stdout: '', stderr: 'npm error code E404' })), '');
  assert.throws(() => npmView('@s/x@1', 'version', fake({ status: 1, stdout: '', stderr: 'npm error code E401' })), /E401/);
  assert.throws(() => npmView('@s/x@1', 'version', fake({ status: 1, stdout: '', stderr: 'npm error code ECONNRESET' })), /ECONNRESET/);
  assert.equal(npmView('@s/x@1', 'version', fake({ status: 0, stdout: '1\n', stderr: '' })), '1\n');
});

test('tagTarget: new publish tags this commit; already-published tags its gitHead or nothing', () => {
  assert.equal(tagTarget({ alreadyPublished: false, gitHead: '', sha: 'abc' }), 'abc');
  assert.equal(tagTarget({ alreadyPublished: true, gitHead: 'def\n', sha: 'abc' }), 'def');
  assert.equal(tagTarget({ alreadyPublished: true, gitHead: '', sha: 'abc' }), null);
  assert.equal(tagTarget({ alreadyPublished: true, gitHead: undefined, sha: 'abc' }), null);
});

const HEAD = 'a1'.repeat(20);
const ok = (stdout = '') => ({ status: 0, stdout, stderr: '' });
const failed = (stderr) => ({ status: 128, stdout: '', stderr });

/** An exec answering npm with `gitHead` and git with `fetch`, recording each git call. */
function fakeExec({ gitHead = '', fetch = ok() }) {
  const git = [];
  const exec = (cmd, args) => {
    if (cmd === 'npm') return ok(gitHead);
    git.push(args);
    return fetch;
  };
  return { exec, git };
}
const published = { alreadyPublished: true, spec: '@s/x@1', sha: 'abc' };

test('isCommitSha: 40 lowercase hex digits only', () => {
  assert.equal(isCommitSha(HEAD), true);
  for (const bad of ['', undefined, 'main', HEAD.slice(1), `${HEAD}0`, `${HEAD}\n`, '--upload-pack=x']) {
    assert.equal(isCommitSha(bad), false, String(bad));
  }
});

test('regression: an already-published version fetches its gitHead before it is tagged', () => {
  // regression: CI checks out at depth 1, so `git tag -a <tag> <gitHead>` exited 128.
  const { exec, git } = fakeExec({ gitHead: `${HEAD}\n` });
  assert.deepEqual(resolveTagTarget(published, exec), { target: HEAD });
  assert.deepEqual(git, [['fetch', '--no-tags', '--depth=1', 'origin', HEAD]]);
});

test('regression: a gitHead that was never pushed is skipped with a reason', () => {
  const { exec } = fakeExec({ gitHead: HEAD, fetch: failed(`fatal: remote error: upload-pack: not our ref ${HEAD}`) });
  const { target, reason } = resolveTagTarget(published, exec);
  assert.equal(target, null);
  assert.match(reason, /never pushed/);
});

test('fetchCommit: a failure other than a missing commit throws', () => {
  assert.throws(() => fetchCommit(HEAD, () => failed('fatal: Could not resolve host: github.com')), /resolve host/);
});

test('resolveTagTarget: no git call for a missing or malformed gitHead, or a new publish', () => {
  for (const [gitHead, why] of [['', /no gitHead/], ['--upload-pack=x', /not a commit sha/]]) {
    const { exec, git } = fakeExec({ gitHead });
    const { target, reason } = resolveTagTarget(published, exec);
    assert.equal(target, null);
    assert.match(reason, why);
    assert.deepEqual(git, []);
  }
  const { exec, git } = fakeExec({});
  assert.deepEqual(resolveTagTarget({ ...published, alreadyPublished: false }, exec), { target: 'abc' });
  assert.deepEqual(git, []);
});

test('regression: platforms.json matches the bfi-node.yml build matrix', () => {
  const listed = JSON.parse(readFileSync(new URL('../crates/bfi-node/platforms.json', import.meta.url), 'utf8')).platforms;
  const yml = readFileSync(new URL('../.github/workflows/bfi-node.yml', import.meta.url), 'utf8');
  const matrix = [...yml.matchAll(/^\s+platform:\s*(\S+)\s*$/gm)].map((m) => m[1]);
  assert.deepEqual([...matrix].sort(), [...listed].sort());
});

test('copyNotices: every file byte for byte, and a missing one throws', () => {
  const to = mkdtempSync(join(tmpdir(), 'bfi-notices-'));
  const from = mkdtempSync(join(tmpdir(), 'bfi-root-'));
  try {
    copyNotices(to);
    for (const name of BFI_NOTICES) assert.deepEqual(readFileSync(join(to, name)), readFileSync(join(REPO_ROOT, name)));
    writeFileSync(join(from, 'LICENSE'), 'x');
    assert.throws(() => copyNotices(to, from), /THIRD_PARTY_NOTICES/);
  } finally {
    for (const dir of [to, from]) rmSync(dir, { recursive: true, force: true });
  }
});

test('regression: a package is not published with the committed notices, which lack the standard library', () => {
  // regression: only the collect step of the workflow added the section, so a lost step would have published without it.
  const to = mkdtempSync(join(tmpdir(), 'bfi-notices-'));
  const from = mkdtempSync(join(tmpdir(), 'bfi-root-'));
  try {
    assert.throws(() => addNotices(to), /THIRD_PARTY_NOTICES has no Rust standard library section/);
    const built = `crates\n${STD_BEGIN}\nx\n${STD_END}\n`;
    writeFileSync(join(from, 'LICENSE'), 'MIT');
    writeFileSync(join(from, 'THIRD_PARTY_NOTICES'), built);
    writeFileSync(join(from, 'NOTICE.md'), 'Keep it');
    addNotices(to, from);
    assert.equal(readFileSync(join(to, 'THIRD_PARTY_NOTICES'), 'utf8'), built);
  } finally {
    for (const dir of [to, from]) rmSync(dir, { recursive: true, force: true });
  }
});

test('regression: NOTICE.md names the copyright holder of LICENSE', () => {
  const [holder] = /^Copyright .+$/m.exec(readFileSync(join(REPO_ROOT, 'LICENSE'), 'utf8'));
  assert.ok(readFileSync(join(REPO_ROOT, 'NOTICE.md'), 'utf8').split(/\r?\n/).includes(holder.trim()), holder);
});

for (const crate of ['bfi-node', 'bfi-web']) {
  test(`regression: ${crate} ships LICENSE, THIRD_PARTY_NOTICES and NOTICE.md, and never commits the copies`, () => {
    // regression: both packages reached npm with neither file.
    const dir = join(REPO_ROOT, 'crates', crate);
    const { files } = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8'));
    const ignored = readFileSync(join(dir, '.gitignore'), 'utf8').split(/\r?\n/);
    for (const name of BFI_NOTICES) {
      assert.ok(files.includes(name), `package.json files lacks ${name}`);
      assert.ok(ignored.includes(`/${name}`), `.gitignore lacks /${name}`);
    }
  });
}

const pkg = { name: '@s/x', version: '1.0.0' };
const missing = failed('npm error code E404');

test('regression: the read-only gate skips only a published and tagged version', () => {
  for (const [answer, tag, build] of [[missing, '', true], [ok(pkg.version), '', true], [ok(pkg.version), HEAD, false]]) {
    const calls = [];
    assert.equal(needsBuild(pkg, 'x-v', (cmd, args) => {
      calls.push([cmd, ...args]);
      return cmd === 'npm' ? answer : ok(tag);
    }), build);
    const expected = [['npm', 'view', '@s/x@1.0.0', 'version']];
    if (answer !== missing) expected.push(['git', 'ls-remote', '--tags', '--refs', 'origin', 'refs/tags/x-v1.0.0']);
    assert.deepEqual(calls, expected);
  }
  assert.throws(() => needsBuild(pkg, 'x-v', cmd => cmd === 'npm' ? ok(pkg.version) : failed('timeout')), /Cannot check release tag/);
});

test('regression: both gates fail closed on registry errors or an unexpected successful answer', () => {
  for (const result of [failed('npm error code E401'), failed('npm error code E503\n404 Not Found'), failed('timeout'), ok(''), ok('1.0.1')]) {
    const exec = () => result;
    assert.throws(() => needsBuild(pkg, 'x-v', exec), /npm/);
    assert.throws(() => publishIfMissing(pkg, '.', { NODE_AUTH_TOKEN: 'test' }, exec, assert.fail), /npm/);
  }
});

test('regression: a new publish accepts the OIDC environment of Trusted Publishing without a token, and refuses neither', () => {
  // regression: only NODE_AUTH_TOKEN counted, so removing the NPM_TOKEN secret would have stopped every publish.
  const publish = (env) => {
    const calls = [];
    publishIfMissing(pkg, '.', env, () => missing, (...args) => calls.push(args));
    return calls.length;
  };
  const url = 'https://token.actions.example';
  assert.equal(publish({ ACTIONS_ID_TOKEN_REQUEST_URL: url }), 1);
  assert.equal(publish({ NODE_AUTH_TOKEN: '', ACTIONS_ID_TOKEN_REQUEST_URL: url }), 1); // the secret is not set
  for (const env of [{}, { NODE_AUTH_TOKEN: ' ', ACTIONS_ID_TOKEN_REQUEST_URL: '' }]) assert.throws(() => publish(env), /NPM_TOKEN/);
});

test('regression: a second npm check skips an intervening publish without needing a token for tag recovery', () => {
  const answers = [missing, ok(pkg.version)];
  const exec = () => answers.shift();
  assert.equal(needsBuild(pkg, 'x-v', exec), true);
  assert.equal(publishIfMissing(pkg, '.', {}, exec, assert.fail), false);
  assert.equal(answers.length, 0);
  assert.throws(() => publishIfMissing(pkg, '.', {}, () => missing, assert.fail), /NPM_TOKEN/);
  const calls = [];
  assert.equal(publishIfMissing(pkg, '.', { NODE_AUTH_TOKEN: 'test' }, () => missing, (...args) => calls.push(args)), true);
  assert.deepEqual(calls, [['npm', ['publish', '--access', 'public', '--provenance'], { cwd: '.', stdio: 'inherit' }]]);
});
