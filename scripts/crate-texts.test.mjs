// Which licence texts a crate brings (crate-texts.mjs), with made-up crates; no cargo or registry needed.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readdirSync } from 'node:fs';
import { join } from 'node:path';
import { completeTexts, EXTRA_FILES, headerOf, NOT_SHIPPED, UPSTREAM } from './crate-texts.mjs';
import { REPO_ROOT } from './notices.mjs';

const sha256 = (text) => createHash('sha256').update(text).digest('hex');
const record = (over = {}) => ({
  name: 'a', version: '1.0.0', manifest_path: '/reg/a/Cargo.toml', authors: [], repository: null,
  artefact: 'bfi', licenseId: 'MIT', text: 'A', sourcePath: '/reg/a/LICENSE', found: true, ...over,
});
/** completeTexts over a crate whose directory holds `files` ({path: text}); tables empty unless given. */
const complete = (records, files, tables = {}) => completeTexts(records, {
  list: () => Object.keys(files),
  read: (path) => files[path.replaceAll('\\', '/').replace('/reg/a/', '')],
  extra: [], notShipped: [], upstream: [], ...tables,
});
const texts = (result) => result.records.map((r) => r.text);

test('regression: the licence file of a crate comes before the headers of its sources, and none is dropped', () => {
  // regression: "ISC: ring 0.17.14" printed an Intel C header, and LICENSE-other-bits was missing.
  const result = complete([
    record({ sourcePath: '/reg/a/x.h', text: '/* Copyright Intel\n * Permission */\nint x;\n' }),
    record({ sourcePath: '/reg/a/LICENSE-other-bits', text: 'Copyright Brian Smith\n' }),
  ], { 'LICENSE-other-bits': 'Copyright Brian Smith\n' });
  assert.deepEqual(texts(result), ['Copyright Brian Smith', 'Copyright Intel\nPermission']);
  assert.deepEqual(result.problems, []);
});

test('regression: a crate known only by a source header still brings its LICENSE.md', () => {
  // regression: moxcms and pxfm printed Rust source instead of their LICENSE.md.
  const source = '/*\n * // Copyright (c) Ann. All rights reserved.\n * //\n * // Redistribution\n */\n#![allow(x)]\n';
  const result = complete([record({ licenseId: 'BSD-3-Clause', sourcePath: '/reg/a/src/lib.rs', text: source })], { 'LICENSE.md': 'BSD, Ann', 'LICENSE-APACHE.md': 'Apache' });
  assert.deepEqual(texts(result), ['BSD, Ann', 'Copyright (c) Ann. All rights reserved.\n\nRedistribution']);
});

test('regression: the COPYRIGHT and THIRD-PARTY files of a crate are printed too', () => {
  // regression: crossbeam-channel and parking have a LICENSE-THIRD-PARTY that cargo-about did not report.
  const files = { 'LICENSE-MIT': 'A', 'LICENSE-THIRD-PARTY': 'Copyright Bob', COPYRIGHT: 'Copyright Ann', 'LICENSE-APACHE': 'Apache' };
  assert.deepEqual(texts(complete([record()], files)), ['A', 'Copyright Ann', 'Copyright Bob']);
});

test('headerOf: the first comment without its marks; a text without a notice stays whole', () => {
  assert.equal(headerOf('// Copyright 2015 B.\n//\n// Permission\n\nuse x;\n// later\n'), 'Copyright 2015 B.\n\nPermission');
  assert.equal(headerOf('// about\nMIT'), '// about\nMIT');
});

test('regression: a licence file inside a crate is printed, and an unknown one fails', () => {
  // regression: tree-sitter compiles ICU headers covered by src/unicode/LICENSE, and no notice named them.
  const files = { LICENSE: 'A', 'src/unicode/LICENSE': 'ICU text' };
  const entry = { crate: 'a', version: '1.0.0', file: 'src/unicode/LICENSE', license: 'ICU' };
  const known = complete([record(), record({ artefact: 'bfi-node' })], files, { extra: [entry] });
  assert.deepEqual(known.problems, []);
  assert.deepEqual(known.records.filter((r) => r.licenseId === 'ICU').map((r) => [r.artefact, r.text]), [['bfi', 'ICU text'], ['bfi-node', 'ICU text']]);
  assert.match(complete([record()], files).problems.join(), /a 1\.0\.0 carries src\/unicode\/LICENSE/);
});

test('an extra file entry fails when its file or its version is gone', () => {
  const entry = { crate: 'a', version: '1.0.0', file: 'src/x/LICENSE', license: 'MIT' };
  for (const table of ['extra', 'notShipped']) {
    assert.match(complete([record()], { LICENSE: 'A' }, { [table]: [entry] }).problems.join(), /has no src\/x\/LICENSE any more/);
    assert.match(complete([record({ version: '1.0.1' })], { LICENSE: 'A' }, { [table]: [entry] }).problems.join(), /a 1\.0\.0 \(src\/x\/LICENSE\) is in no binary/);
  }
});

test('a file that is not compiled gives no text, also when cargo-about reports it', () => {
  const result = complete([record(), record({ sourcePath: '/reg/a/node_modules/w/LICENSE', text: 'npm' })], { LICENSE: 'A', 'node_modules/w/LICENSE': 'npm' }, {
    notShipped: [{ crate: 'a', version: '1.0.0', file: 'node_modules/', reason: 'test' }],
  });
  assert.deepEqual([texts(result), result.problems], [['A'], []]);
});

const template = { found: false, sourcePath: null, text: 'Copyright (c) <year> <copyright holders>' };
const upstream = [{ crates: ['a 1.0.0'], license: 'MIT', repository: 'https://example.com/a', commit: 'abc', path: 'LICENSE', file: 'a.txt', sha256: sha256('Real, Ann\n') }];

test('regression: a crate published without a licence file gets the one of its repository, with its address', () => {
  // regression: tree-sitter and napi printed a template although their repositories have a licence.
  const { records, problems } = complete([record(template)], { 'Cargo.toml': '' }, { upstream, readUpstream: () => 'Real, Ann\r\n' });
  assert.deepEqual([records.map((r) => r.text), problems], [['Real, Ann'], []]);
  assert.equal(records[0].note, 'licence from https://example.com/a/blob/abc/LICENSE');
  assert.match(texts(complete([record(template)], { 'Cargo.toml': '' })).join(), /published without a licence file/);
});

test('a repository licence fails when it was edited, its crate is gone, or the crate has its own', () => {
  const run = (over, files, text = 'Real, Ann\n') => complete([record({ ...template, ...over })], files, { upstream, readUpstream: () => text }).problems.join();
  assert.match(run({}, {}, 'edited'), /a\.txt is not the text of its sha256/);
  assert.match(run({ version: '1.0.1' }, {}), /a 1\.0\.0 is in no binary any more/);
  assert.match(run({}, { LICENSE: 'A' }), /has its own licence file/);
});

test('the committed tables: ICU, a reason for each file left out, and no unused text', () => {
  assert.ok(EXTRA_FILES.some((e) => e.crate === 'tree-sitter' && e.file === 'src/unicode/LICENSE'));
  for (const entry of NOT_SHIPPED) assert.ok(entry.reason, entry.file);
  const committed = readdirSync(join(REPO_ROOT, 'scripts', 'crate-license-texts')).filter((file) => file !== 'index.json').sort();
  assert.deepEqual([...new Set(UPSTREAM.map((entry) => entry.file))].sort(), committed);
  for (const entry of UPSTREAM) assert.match(entry.commit, /^[0-9a-f]{40}$/, entry.file);
  const edited = completeTexts([], { extra: [], notShipped: [] }).problems.filter((problem) => /sha256/.test(problem));
  assert.deepEqual(edited, []);
});
