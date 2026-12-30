// The Rust standard library section of a shipped THIRD_PARTY_NOTICES (rust-std-notices.mjs), on a small page.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { REPO_ROOT } from './notices.mjs';
import { decode, lost, renderStd, sameNotices, splitStd, STD_BEGIN, STD_END, Texts, toText, withStd } from './rust-std-notices.mjs';

const read = (file) => readFileSync(join(REPO_ROOT, file), 'utf8').replaceAll('\r\n', '\n');
const page = (inner) => `<!DOCTYPE html>\n<html>\n<head><title>t</title></head>\n<body>\n<h1>Copyright notices for The Rust Standard Library</h1>\n${inner}\n</body>\n</html>\n`;
/** Entities, nested lists and pre blocks; no text twice. */
const PAGE = page(`<ul>
  <li><a href="#a">In-tree</a>
    <ul><li>nested &amp; deep</li></ul>
  </li>
</ul>
<p><b>Copyright:</b> 2014 Alex &#60;alex@x.org&#62;</p>
<details><summary><code>LICENSE-MIT</code></summary>
<pre>
Copyright (c) 2014 Alex
  &#34;AS IS&#34;, it&#39;s   free
</pre></details>
<pre>Copyright (c) 2015 Ann &#x3c;ann&gt;</pre>`);
const std = (...pages) => renderStd(pages.map((html, i) => ({ version: `rustc 1.${i}.0`, html })), { minChars: 0 });
const copyrights = (text) => text.match(/copyright/gi).length;

test('toText: entities, nested lists and pre blocks as plain text', () => {
  const texts = new Texts();
  const text = toText(PAGE, texts);
  assert.match(text, /^- In-tree$/m);
  assert.match(text, /^ {2}- nested & deep$/m);
  assert.match(text, /^Copyright: 2014 Alex <alex@x\.org>$/m);
  assert.match(text, /^LICENSE-MIT\n+licence text 1$/m);
  assert.doesNotMatch(text, /<\/?(p|b|ul|li|pre|code)>|&#?\w+;/);
  assert.deepEqual(texts.list, ['Copyright (c) 2014 Alex\n  "AS IS", it\'s   free', 'Copyright (c) 2015 Ann <ann>']);
});

test('without repeated texts, the page and the section name a copyright equally often', () => {
  // One more: the introduction of the section names COPYRIGHT-library.html.
  assert.equal(copyrights(std(PAGE)) - 1, copyrights(PAGE));
});

test('an equal text is printed once, also across toolchains; a different copyright line keeps texts apart', () => {
  const again = page('<pre>MIT\nCopyright A</pre><pre>MIT  \n\nCopyright A</pre><pre>MIT\nCopyright B</pre>');
  const section = std(again, again);
  assert.equal(section.match(/^Copyright A$/gm).length, 1);
  assert.equal(section.match(/^Copyright B$/gm).length, 1);
  assert.equal(section.match(/^licence text 1$/gm).length, 5); // two references per page, one heading
  assert.match(section, /^rustc 1\.0\.0$/m);
  assert.match(section, /^rustc 1\.1\.0$/m);
});

test('lost: a copyright line or a licence text that is missing', () => {
  const section = std(PAGE);
  assert.deepEqual(lost(PAGE, section), []);
  assert.deepEqual(lost(PAGE, section.replace('Copyright: 2014 Alex', '')), ['Copyright: 2014 Alex <alex@x.org>']);
  assert.equal(lost(PAGE, section.replace('"AS IS"', 'AS IS')).length, 1);
});

test('a page without its heading, a short page and an unknown entity fail', () => {
  assert.throws(() => std('<html><body><h1>Other</h1></body></html>'), /has no heading/);
  assert.throws(() => renderStd([{ version: 'rustc 1', html: PAGE }]), /at least 100000 expected/);
  assert.throws(() => decode('&hellip;'), /unknown HTML entity &hellip;/);
});

test('regression: text in angle brackets that nobody escaped fails, it is not dropped as a tag', () => {
  // regression: `<Ann@x.org>` was removed by the converter and by the check for lost notices alike.
  for (const text of ['<Ann@x.org>', '<b@x.org>', '<Ann Lee', '<!-- Copyright Ann -->', '<p@x>']) {
    assert.throws(() => std(page(`<p>Copyright 2014 Ann ${text}</p>`)), /not a known HTML tag: </, text);
    assert.throws(() => std(page(`<pre>Copyright 2014 Ann ${text}</pre>`)), /not a known HTML tag: </, text);
  }
  assert.match(std(page('<p class="x">1 < 2, Copyright <a href="#a">Ann</a><br/></p>')), /1 < 2, Copyright Ann/);
});

test('withStd: at the end of the file, and replaced when it is there', () => {
  const once = withStd('hand\r\n', std(PAGE));
  assert.ok(once.startsWith(`hand\n\n\n${STD_BEGIN}\n`));
  assert.ok(once.endsWith(`\n${STD_END}\n`));
  assert.equal(withStd(once, std(PAGE)), once);
  assert.throws(() => withStd('hand', std(page(`<pre>\n${STD_END}\n</pre>`))), /found 1 and 2/);
});

test('regression: splitStd finds the section by its markers, and broken markers are not "no section"', () => {
  // regression: readers could only look for the heading, so a cut file looked like one without the section.
  const section = `${STD_BEGIN}\nx\n${STD_END}`;
  assert.deepEqual(splitStd(`a\n${section}\nb\n`), { rest: 'a\nb\n', section });
  assert.deepEqual(splitStd(`a\n${section}\nb\n`.replaceAll('\n', '\r\n')), { rest: 'a\nb\n', section });
  assert.deepEqual(splitStd('a\nRust standard library\n'), { rest: 'a\nRust standard library\n', section: null });
  for (const bad of [STD_BEGIN, STD_END, `${STD_END}\n${STD_BEGIN}`, `${section}\n${section}`, `${section}\n${STD_END}`]) {
    assert.throws(() => splitStd(bad), /one begin marker and one end marker/, bad);
  }
});

test('sameNotices: the build jobs must agree, and each must have the section', () => {
  const text = `x\n${STD_BEGIN}\n1\n${STD_END}\n`;
  assert.equal(sameNotices([['a', text], ['b', text]]), text);
  assert.throws(() => sameNotices([['a', text], ['b', `${text}2`]]), /a and b differ/);
  assert.throws(() => sameNotices([['a', 'x']]), /a has no Rust standard library section/);
  assert.throws(() => sameNotices([]), /no THIRD_PARTY_NOTICES/);
});

/**
 * What each workflow runs: the build that compiles a shipped binary, and the toolchains of that build.
 * `publish` is the job of release.yml that ships what a build-only workflow made.
 */
const BUILDS = {
  'cli-release.yml': { build: 'cargo build --release --locked -p bfi --features webgpu', collect: true },
  'synapse.yml': { build: 'cargo build --release --locked -p bfi --features webgpu', collect: false },
  'bfi-node.yml': { build: 'node crates/bfi-node/build.mjs', collect: true, publish: 'publish-bfi-node' },
  'bfi-web.yml': { build: 'npm run build\n', add: 'add default "$tc"', collect: true, publish: 'publish-bfi-web' },
};
const releaseJob = (name) => read('.github/workflows/release.yml').split(`\n  ${name}:\n`)[1].split(/\n {2}[\w-]+:\n/)[0];

for (const [file, { build, add = 'add', collect, publish }] of Object.entries(BUILDS)) {
  test(`regression: ${file} adds the standard library notices before it compiles, and ships that file`, () => {
    // regression: the standard library is in every binary, and no notice named it.
    const workflow = read(`.github/workflows/${file}`) + (publish ? releaseJob(publish) : '');
    const at = workflow.indexOf(`node scripts/rust-std-notices.mjs ${add}\n`);
    assert.ok(at > 0 && at < workflow.indexOf(build), 'added before the build');
    if (!collect) return;
    assert.match(workflow.slice(at), /name: notices-\S.*\n\s+path: THIRD_PARTY_NOTICES\n/);
    const collected = workflow.indexOf('node scripts/rust-std-notices.mjs collect notices\n');
    assert.ok(collected > at, 'collected after the build');
    const shipped = publish ? 'node scripts/npm-publish.mjs crates/' : 'cp LICENSE THIRD_PARTY_NOTICES';
    assert.ok(collected < workflow.indexOf(shipped), 'collected before it ships');
    assert.ok(workflow.lastIndexOf('uses: ./.github/actions/crate-notices') < (file === 'bfi-node.yml' ? collected : at), 'checked while the file is as committed');
  });
}

test('regression: the committed THIRD_PARTY_NOTICES says that release builds add the section', () => {
  const notices = read('THIRD_PARTY_NOTICES');
  assert.match(notices, /^Release builds add the notices of the Rust standard library at the end \(scripts\/rust-std-notices\.mjs\)\.$/m);
  assert.equal(splitStd(notices).section, null,'the section is added by the build, never committed');
});
