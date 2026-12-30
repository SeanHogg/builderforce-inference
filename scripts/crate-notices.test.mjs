// The crate section of THIRD_PARTY_NOTICES: what is in it, and which crates may ship. No cargo needed here;
// `crate-notices.mjs --check` holds the committed section to Cargo.lock.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  aboutConfig, ARTEFACTS, builtRecords, CARGO_ABOUT_VERSION, cargoTree, exceptionProblems, EXCEPTIONS, recordsOf,
  renderSection, SECTION_START, thirdParty, withSection,
} from './crate-notices.mjs';
import { completeTexts, licenseFileFor, noticeText, placeholdersIn } from './crate-texts.mjs';
import { REPO_ROOT } from './notices.mjs';

const read = (file) => readFileSync(join(REPO_ROOT, file), 'utf8').replaceAll('\r\n', '\n');
const CRATES_IO = 'registry+https://github.com/rust-lang/crates.io-index';
const record = (over = {}) => ({
  name: 'a', version: '1.0.0', source: CRATES_IO, manifest_path: '/reg/a-1.0.0/Cargo.toml', authors: [], repository: null,
  artefact: 'bfi', licenseId: 'MIT', text: 'A', found: true, ...over,
});
const optionExt = (over = {}) => record({ name: 'option-ext', version: '0.2.0', licenseId: 'MPL-2.0', text: 'MPL', ...over });

test('the option-ext exception holds for the published crate at the shipped version', () => {
  assert.deepEqual(exceptionProblems([optionExt(), record()]), []);
});

test('the MPL-2.0 exception covers option-ext 0.2.0 only, and no other MPL crate', () => {
  assert.deepEqual(EXCEPTIONS.map((e) => [e.crate, e.versions, e.license]), [['option-ext', ['0.2.0'], 'MPL-2.0']]);
  assert.doesNotMatch(read('scripts/crate-licenses.toml'), /MPL/);
  assert.match(exceptionProblems([optionExt(), record({ licenseId: 'MPL-2.0' })]).join(), /a 1\.0\.0 is MPL-2\.0 and has no exception/);
  assert.match(exceptionProblems([optionExt(), optionExt({ version: '0.3.0' })]).join(), /option-ext 0\.3\.0: the exception covers 0\.2\.0 only/);
  assert.match(exceptionProblems([optionExt({ licenseId: 'MIT' })]).join(), /is MIT now/);
});

test('a patched or vendored copy fails: "unmodified" no longer holds', () => {
  for (const source of [null, 'git+https://github.com/x/option-ext#abc', 'registry+https://example.com/index']) {
    assert.match(exceptionProblems([optionExt({ source })]).join('\n'), /may be modified/, String(source));
  }
  // The same terms, read from the manifest: no [patch] or [replace], and no dependency on it from elsewhere.
  const manifest = read('Cargo.toml');
  assert.doesNotMatch(manifest, /^\[(patch|replace)\b/m);
  const locked = read('Cargo.lock').split('[[package]]').filter((entry) => entry.includes('name = "option-ext"'));
  assert.equal(locked.length, 1);
  assert.ok(locked[0].includes(`source = "${CRATES_IO}"`));
});

test('an exception for a crate no binary contains is reported', () => {
  assert.match(exceptionProblems([record()]).join(), /option-ext 0\.2\.0 is excepted but not in any binary/);
});

test('aboutConfig: the accepted list, then one section per exception', () => {
  assert.equal(aboutConfig('accepted = ["MIT"]\n'), 'accepted = ["MIT"]\n\n[option-ext]\naccepted = ["MPL-2.0"]\n');
});

test('recordsOf: one record per crate and licence; a template text is not a found one', () => {
  const report = { licenses: [{ id: 'MIT', text: 't', source_path: null, used_by: [{ crate: { name: 'a' } }, { crate: { name: 'b' } }] }] };
  assert.deepEqual(recordsOf(report, 'bfi').map((r) => [r.name, r.artefact, r.licenseId, r.found]), [['a', 'bfi', 'MIT', false], ['b', 'bfi', 'MIT', false]]);
});

test('licenseFileFor: the file named for the licence, else one that names none', () => {
  assert.equal(licenseFileFor(['license-apache-2.0', 'license-mit'], 'MIT'), 'license-mit');
  assert.equal(licenseFileFor(['LICENSE-APACHE', 'LICENSE-CC0', 'LICENSE-MIT0'], 'Apache-2.0'), 'LICENSE-APACHE');
  assert.equal(licenseFileFor(['LICENSE_A2', 'LICENSE_CC0'], 'Apache-2.0'), 'LICENSE_A2');
  assert.equal(licenseFileFor(['Cargo.toml', 'LICENSE.txt'], 'MIT'), 'LICENSE.txt');
  assert.equal(licenseFileFor(['LICENSE-APACHE'], 'MIT'), null);
  assert.equal(licenseFileFor(['LICENSE-MIT0'], 'MIT'), null);
});

test('regression: a template licence is replaced by the crate\'s own file, or names its authors', () => {
  // regression: cargo-about gave "Copyright (c) <year> <copyright holders>" for Microsoft's windows crates, and the
  // replacement printed "Copyright (c) the objc2-app-kit authors", a line nobody wrote.
  const template = 'MIT License\n\nCopyright (c) <year> <copyright holders>\n\nPermission';
  const files = { 'license-mit': 'Copyright (c) Microsoft Corporation.\r\n' };
  const fs = (names) => ({ readDir: () => names, read: (file) => files[file.replaceAll('\\', '/').split('/').pop()] });
  assert.equal(noticeText(record({ found: false, text: template }), fs(['license-mit'])), 'Copyright (c) Microsoft Corporation.');
  const named = noticeText(record({ found: false, text: template, authors: ['Ann'] }), fs([]));
  assert.match(named, /The package a 1\.0\.0 has no licence file/);
  assert.match(named, /^Authors, by the package: Ann\. Source: /m);
  assert.match(named, /MIT License\n\nPermission$/);
  assert.match(noticeText(record({ found: false, text: template }), fs([])), /The package names no authors\./);
  assert.doesNotMatch(named, /copyright \(c\)|<year>/i);
});

test('regression: a template line that ends in blanks is replaced too, and an unfilled one never ships', () => {
  // regression: cargo-about's BSD template ends "Copyright (c) <year> <owner>." with a blank, so the line stayed.
  for (const line of ['Copyright (c) <year> <owner>. ', 'Copyright (c) <year> <owner> \t', 'Copyright (c) <year> <owner>. All rights reserved. \r', 'Copyright (c) <year> <copyright holders>']) {
    const text = noticeText(record({ found: false, text: `${line}\n\nRedistribution` }), { readDir: () => [], read: () => '' });
    assert.deepEqual(placeholdersIn(text), [], line);
    assert.match(text, /\n\nRedistribution$/, line);
    assert.equal(placeholdersIn(line).length, 1, line);
  }
  assert.equal(placeholdersIn("Copyright (c) 4-digit year, Company or Person's Name\n<copyright notice>\n(c) [year] [fullname]").length, 3);
  assert.deepEqual(placeholdersIn('   Copyright [yyyy] [name of copyright owner]\nauthors <a@example.com>'), [], 'the appendix of Apache-2.0');
  assert.deepEqual(placeholdersIn(read('THIRD_PARTY_NOTICES')), []);
});

test('regression: a crate that no target builds is left out, and one that cargo-about left out fails', () => {
  // regression: Windows and Linux in one cargo-about call gave windows_x86_64_gnu, which neither build has.
  const built = 'bfi v2.0.0 (C:\\r\\crates\\bfi)\na v1.0.0\nb v1.0.0+4\na v1.0.0 (*)\n';
  const any = `${built}gnu v1.0.0\na v1.0.1\n`;
  const records = [record({ name: 'bfi', version: '2.0.0' }), record(), record({ name: 'b', version: '1.0.0+4' }), record({ name: 'gnu' }), record({ version: '1.0.1' }), record({ name: 'macro' })];
  assert.deepEqual(builtRecords(records, { built, any }).map((r) => `${r.name} ${r.version}`), ['bfi 2.0.0', 'a 1.0.0', 'b 1.0.0+4', 'macro 1.0.0']);
  assert.throws(() => builtRecords(records.slice(1), { built, any }), /does not report bfi 2\.0\.0, which cargo builds in/);
  assert.throws(() => builtRecords(records, { built: '', any }), /does not report any crate/);
  assert.doesNotMatch(read('THIRD_PARTY_NOTICES'), /windows_x86_64_gnu/);
});

test('regression: another repository can check its own crates, for every target and without build-only crates', () => {
  // regression: cargo-about dropped two macOS crates of Spawn (one dependency declared for iOS and for macOS), and
  // completeTexts reported 33 entries of our tables on its crates.
  const calls = [];
  const trees = cargoTree({ crate: 'x', targets: ['w', 'm'], args: ['--features', 'f'] }, { cwd: '/spawn', exec: (command, args, cwd) => (calls.push([command, args.join(' '), cwd]), `${args.at(-3)} v1.0.0`) });
  assert.deepEqual(trees, { built: 'w v1.0.0\nm v1.0.0', any: 'all v1.0.0' });
  assert.deepEqual(calls[0], ['cargo', 'tree --locked --edges normal,no-proc-macro --prefix none --format {p} -p x --target w --features f', '/spawn']);
  assert.throws(() => builtRecords([record({ name: 'w' })], trees), /does not report m 1\.0\.0/);
  const own = completeTexts([record()], { extra: [], notShipped: [], upstream: [], list: () => ['LICENSE'], read: () => 'A' });
  assert.deepEqual(own.problems, []);
});

test('noticeText: a NOTICE file is kept with the licence', () => {
  const fs = { readDir: () => ['NOTICE', 'LICENSE'], read: () => 'Product by X\n' };
  assert.equal(noticeText(record({ text: 'Apache\n' }), fs), 'Apache\n\nProduct by X');
});

test('renderSection: each crate once with its binaries, equal texts once, an excepted crate with its source', () => {
  const section = renderSection([record({ name: 'b' }), record(), record({ artefact: 'bfi-node' }), optionExt()], { textOf: (r) => r.text });
  assert.ok(section.startsWith(SECTION_START));
  assert.match(section, /^ {2}a 1\.0\.0 {2}MIT {2}\(bfi, bfi-node\)$/m);
  assert.match(section, /^MIT: a 1\.0\.0, b 1\.0\.0$/m);
  assert.equal(section.match(/^A$/gm).length, 1);
  assert.match(section, /^https:\/\/static\.crates\.io\/crates\/option-ext\/option-ext-0\.2\.0\.crate$/m);
  assert.match(section, /ship it unmodified/);
});

test('regression: every different text of a crate is printed, each once', () => {
  // regression: only the first text per crate and licence was kept, which dropped 57 texts of 12 crates.
  const uses = ['bfi', 'bfi-node'].flatMap((artefact) => ['Copyright Intel', 'Copyright Brian Smith'].map((text) => record({ artefact, text })));
  const section = renderSection(uses);
  assert.equal(section.match(/^Copyright Intel$/gm).length, 1);
  assert.equal(section.match(/^Copyright Brian Smith$/gm).length, 1);
  assert.equal(section.match(/^MIT: a 1\.0\.0$/gm).length, 2);
  assert.equal(section.match(/^ {2}a 1\.0\.0 {2}MIT {2}\(bfi, bfi-node\)$/gm).length, 1);
});

test('withSection keeps the handwritten part and is stable', () => {
  const once = withSection('hand\n', `${SECTION_START}x\n`);
  assert.ok(once.startsWith('hand\n\n\n'));
  assert.equal(withSection(once, `${SECTION_START}x\n`), once);
});

test('thirdParty: drops our workspace crates only; an unknown local path stays', () => {
  const ours = record({ name: 'bfi', source: null, manifest_path: 'C:\\r\\crates\\bfi\\Cargo.toml' });
  const vendored = record({ name: 'v', source: null, manifest_path: 'C:\\r\\vendor\\v\\Cargo.toml' });
  assert.deepEqual(thirdParty([ours, vendored, record()], 'c:/r').map((r) => r.name), ['v', 'a']);
});

test('regression: the artefacts cover the targets the workflows build, and CI installs the pinned cargo-about', () => {
  const matrix = (file) => [...read(`.github/workflows/${file}`).matchAll(/^\s+target:\s*(\S+)\s*$/gm)].map((m) => m[1]).sort();
  const targets = (name) => [...ARTEFACTS.find((a) => a.name === name).targets].sort();
  assert.deepEqual(targets('bfi'), matrix('cli-release.yml'));
  assert.deepEqual(targets('bf-context'), matrix('cli-release.yml'));
  assert.deepEqual(targets('bfi-node'), matrix('bfi-node.yml'));
  assert.ok(read('.github/actions/crate-notices/action.yml').includes(`VERSION: '${CARGO_ABOUT_VERSION}'`));
});

test('regression: the notices are for the features the workflows build bfi and bf-context with', () => {
  // Built in one command, bf-context would also get the GPU crates of bfi's `webgpu`, and no notice for them.
  const builds = (file, crate) => [...read(`.github/workflows/${file}`).matchAll(/cargo build --release --locked (.+)$/gm)]
    .map(([, flags]) => flags.replace(/ --target .*/, '')).filter((flags) => flags.split(' ').includes(crate));
  const flagsOf = (name) => ['-p', name, ...(ARTEFACTS.find((a) => a.name === name).args ?? [])].join(' ');
  assert.deepEqual(builds('cli-release.yml', 'bfi'), [flagsOf('bfi')]);
  assert.deepEqual(builds('synapse.yml', 'bfi'), [flagsOf('bfi')]);
  assert.deepEqual(builds('cli-release.yml', 'bf-context'), [flagsOf('bf-context')]);
});

test('regression: crate-notices.yml pins its actions and runs on bench branches for every file it checks', () => {
  // regression: checkout and setup-node followed a moving tag, and a bench branch was never checked.
  const workflow = read('.github/workflows/crate-notices.yml');
  const actions = [...workflow.matchAll(/uses: (\S+)/g)].map((m) => m[1]).filter((action) => !action.startsWith('./'));
  assert.equal(actions.length, 3);
  for (const action of actions) assert.match(action, /@[0-9a-f]{40}$/);
  assert.match(workflow, /branches: \[main, 'bench\/\*\*'\]/);
  for (const path of ['scripts/crate-license-texts/**', 'scripts/crate-texts*.mjs', 'scripts/crate-headers*.mjs', 'scripts/crate-notices*.mjs']) assert.ok(workflow.includes(`- '${path}'`), path);
});

test('regression: THIRD_PARTY_NOTICES has the licences of ring, ICU, tree-sitter and napi themselves', () => {
  // regression: these were an Intel header, nothing, and two template texts.
  const notices = read('THIRD_PARTY_NOTICES');
  const section = notices.slice(notices.indexOf(SECTION_START));
  for (const notice of ['Copyright 2015-2025 Brian Smith.', 'Copyright (c) 2018-2024 Max Brunsfeld', 'Copyright (c) 2020-present LongYinan', 'Copyright (c) 1995-2016 International Business Machines Corporation and others']) {
    assert.ok(section.includes(`\n${notice}\n`), notice);
  }
  assert.doesNotMatch(section, /#!\[|^use [\w:{}, *]+;$|^ *\* \/\//m, 'program source is printed as a licence');
});

test('regression: THIRD_PARTY_NOTICES carries the crate section, with the MPL-2.0 text and source link', () => {
  // regression: no artefact carried a notice for any of the crates compiled into it.
  const notices = read('THIRD_PARTY_NOTICES');
  const section = notices.slice(notices.indexOf(SECTION_START));
  assert.ok(notices.includes(SECTION_START));
  for (const { name } of ARTEFACTS) assert.match(section, new RegExp(`^  \\S.*\\(.*\\b${name}\\b.*\\)$`, 'm'), name);
  assert.match(section, /^Mozilla Public License Version 2\.0$/m);
  assert.match(section, /option-ext-0\.2\.0\.crate/);
  assert.doesNotMatch(section, /<copyright holders>|<year>/);
  assert.doesNotMatch(section, /^Copyright \(c\) the \S+ authors$/im, 'an invented copyright line');
});

test('regression: THIRD_PARTY_NOTICES has the notices that only the sources of a crate carry', () => {
  // regression: cargo-about does not report the header of a large source file, so none of these was there.
  const notices = read('THIRD_PARTY_NOTICES');
  for (const notice of [
    'Copyright (c) 2010-2011 Dmitry Vyukov. All rights reserved.', 'Copyright (c) 2019, Google Inc.', 'Copyright 2016 David Judd.',
    'Copyright 2016 Simon Sapin.', 'Copyright 2018 Trent Clarke.', 'Copyright 2022 Rafael Fernández López.', 'Copyright 2023 Daniel McCarney.',
  ]) assert.ok(notices.includes(`\n${notice}\n`), notice);
  assert.match(notices, /^image \S+: notice in its src\/codecs\/jpeg\/transform\.rs; this software is based in part on the work of the Independent JPEG Group$/m);
  assert.match(notices, /^\*ring\* uses an "ISC" license/m);
});
