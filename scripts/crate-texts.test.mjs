// Which licence texts a crate brings (crate-texts.mjs), with made-up crates; no cargo or registry needed.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readdirSync } from 'node:fs';
import { join } from 'node:path';
import { headerOf, noticesOf, sourceNotices } from './crate-headers.mjs';
import { completeTexts, EXTRA_FILES, NOT_SHIPPED, UPSTREAM } from './crate-texts.mjs';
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

const ISC = 'Permission to use, copy, modify, and/or distribute this software for any purpose';
const isc = (...holders) => [...holders, '', ISC].map((line) => `// ${line}`.trimEnd()).join('\n');

test('noticesOf: a comment with a copyright line and its permission, also below the top of the file', () => {
  const source = `use x;\r\n/* ====\r\n * Copyright Ann\r\n * ====\r\n * ${ISC}\r\n */\r\nfn f() {}\r\n// Copyright Bob\r\n// see LICENSE\r\n`;
  assert.deepEqual(noticesOf(source), [`Copyright Ann\n\n${ISC}`]);
  assert.deepEqual(noticesOf(`let s = "/* Copyright, ${ISC} */";`), [], 'a string is no comment');
});

test('sourceNotices: equal permission texts once, with the copyright lines of all files', () => {
  const { notices, unknown } = sourceNotices([['a.rs', isc('Copyright Ann')], ['b.rs', isc('Copyright Ann', 'Copyright Bob')], ['c.rs', '// Copyright C\n// Permission is hereby granted by C']]);
  assert.deepEqual(notices.map(({ license, files, text }) => [license, files, text]), [['ISC', ['a.rs', 'b.rs'], `Copyright Ann\nCopyright Bob\n\n${ISC}`]]);
  assert.deepEqual(unknown, ['c.rs']);
});

test('regression: a notice that only a source file has is printed, and one of an unknown licence fails', () => {
  // regression: futures-channel, image, ring and rustls-webpki have notices that cargo-about never reports.
  const files = { LICENSE: 'A', 'src/q.rs': isc('Copyright Ann'), 'tests/t.rs': isc('Copyright Tom'), 'cipher/c.c': isc('Copyright Zoe') };
  const notShipped = [{ crate: 'a', version: '1.0.0', file: 'cipher/', reason: 'test' }];
  const { records, problems } = complete([record(), record({ artefact: 'bfi-node' })], { ...files, 'cipher/LICENSE': 'Z' }, { notShipped });
  assert.deepEqual(problems, []);
  assert.deepEqual(records.filter((r) => r.licenseId === 'ISC').map((r) => [r.artefact, r.text, r.note]), ['bfi', 'bfi-node'].map((artefact) => [artefact, `Copyright Ann\n\n${ISC}`, 'notice in its src/q.rs']));
  assert.match(complete([record()], { LICENSE: 'A', 'x.c': '/* Copyright Ann\nPermission to use, copy and sell */' }).problems.join(), /a 1\.0\.0: x\.c has a notice of a licence/);
});

test('regression: licence files of every usual name are seen, and a root one is printed unless we do not use it', () => {
  // regression: the LICENSE of ring that says which part has which licence was not printed, and nothing said so.
  for (const file of ['LICENSES/MIT.txt', 'vendor/x/NOTICE', 'vendor/x/MIT-LICENSE.txt', 'x/THIRD_PARTY_NOTICES.txt', 'x/THIRD-PARTY-NOTICES', 'x/LICENSE-foo']) {
    assert.match(complete([record()], { LICENSE: 'A', [file]: 'B' }).problems.join(), /carries .*: add it to EXTRA_FILES/, file);
  }
  const files = { 'LICENSE-MIT': 'A', 'LICENSE-foo': 'Foo', LICENSE: 'which is which', 'THIRD_PARTY_NOTICES.txt': 'Bob', 'LICENSE-APACHE': 'Apache', 'license.rs': 'code' };
  const { records, problems } = complete([record()], files);
  assert.deepEqual([records.map((r) => r.text), problems], [['A', 'which is which', 'Foo', 'Bob'], []]);
  assert.deepEqual(records.map((r) => r.note), [undefined, 'its LICENSE', 'its LICENSE-foo', 'its THIRD_PARTY_NOTICES.txt']);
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
  assert.match(texts(complete([record(template)], { 'Cargo.toml': '' })).join(), /The package a 1\.0\.0 has no licence file/);
});

test('regression: a licence that the repository added later is printed as such, with where to read more', () => {
  // regression: the notes said that objc2 and malloc_buf have no licence file, and their repositories have one now.
  const later = [{ ...upstream[0], later: true, see: 'LICENSE.md' }];
  const { records } = complete([record(template)], {}, { upstream: later, readUpstream: () => 'Real, Ann\n' });
  assert.equal(records[0].note, 'licence from https://example.com/a/blob/abc/LICENSE, added after this version was published; see also LICENSE.md there');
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
