#!/usr/bin/env node
// Writes the crate section of THIRD_PARTY_NOTICES: every Rust crate compiled into a binary we ship, with its
// licence text. Never edit that section by hand.
//
//   node scripts/crate-notices.mjs           rewrite the section
//   node scripts/crate-notices.mjs --check   fail when it is not what Cargo.lock gives (CI)
//
// cargo-about resolves each artefact's own features and targets and fails on a licence that
// scripts/crate-licenses.toml does not accept. Its version is pinned (CARGO_ABOUT_VERSION; CI installs it with
// .github/actions/crate-notices). CARGO_ABOUT names the executable when it is not on PATH.
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { REPO_ROOT } from './notices.mjs';

export const CARGO_ABOUT_VERSION = '0.9.3';

const MAC = ['aarch64-apple-darwin', 'x86_64-apple-darwin'];
const WINDOWS = 'x86_64-pc-windows-msvc';
const LINUX = 'x86_64-unknown-linux-gnu';
const WASM = 'wasm32-unknown-unknown';

/** Every Rust binary we ship, with the targets and features its workflow builds. */
export const ARTEFACTS = [
  { name: 'bfi', crate: 'bfi', targets: [WINDOWS, ...MAC, LINUX] }, // release.yml; synapse.yml bundles the same build
  { name: 'bf-context', crate: 'bf-context', targets: [WINDOWS, ...MAC, LINUX] }, // release.yml
  { name: 'bf-teach-helper', crate: 'bf-teach', targets: [WINDOWS, ...MAC] }, // release.yml, no Linux asset
  { name: 'bfi-node', crate: 'bfi-node', targets: [WINDOWS, ...MAC, LINUX] }, // bfi-node.yml
  { name: 'bfi-web', crate: 'bfi-web', targets: [WASM] }, // bfi-web.yml, pkg/
  { name: 'bfi-web threads', crate: 'bfi-web', targets: [WASM], args: ['--no-default-features', '--features', 'threads'] }, // pkg-threads/
];

/**
 * Crates that ship under a licence crate-licenses.toml does not accept. Each entry covers one crate at the listed
 * versions, as published on crates.io: a new version, a patched or vendored copy, or another crate fails.
 */
export const EXCEPTIONS = [
  {
    crate: 'option-ext',
    versions: ['0.2.0'],
    license: 'MPL-2.0',
    reason: 'a dependency of dirs-sys. MPL-2.0 covers only the files of this crate, and we ship it unmodified',
  },
];

const CRATES_IO = 'registry+https://github.com/rust-lang/crates.io-index';
const RULE = '='.repeat(78);
const LINE = '-'.repeat(78);
/** The first lines of the generated section; everything above them is written by hand. */
export const SECTION_START = `${RULE}\nRust crates compiled into the shipped binaries\n${RULE}\n`;

const byText = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
const label = (crate) => `${crate.name} ${crate.version}`;
/** LF endings, no trailing blanks: the same text from every crate and every checkout. */
const tidy = (text) => text.replace(/\r\n?/g, '\n').replace(/[ \t]+$/gm, '').replace(/^\n+|\n+$/g, '');

/** cargo-about's configuration: the accepted list, plus one section per exception. */
export function aboutConfig(base, exceptions = EXCEPTIONS) {
  return [base.trimEnd(), ...exceptions.map((e) => `\n[${e.crate}]\naccepted = ["${e.license}"]`)].join('\n') + '\n';
}

/** One record per crate and licence of a cargo-about JSON report. `found` is false when it fell back to a template text. */
export function recordsOf(report, artefact) {
  return report.licenses.flatMap((license) =>
    license.used_by.map(({ crate }) => ({ ...crate, artefact, licenseId: license.id, text: license.text, found: Boolean(license.source_path) })),
  );
}

/** What breaks an exception's terms: another crate, version or source under its licence, or nothing left to except. */
export function exceptionProblems(records, exceptions = EXCEPTIONS) {
  const problems = new Set();
  const licenses = new Set(exceptions.map((e) => e.license));
  const used = new Set();
  for (const record of records) {
    const exception = exceptions.find((e) => e.crate === record.name);
    if (!exception && !licenses.has(record.licenseId)) continue;
    if (!exception) problems.add(`${label(record)} is ${record.licenseId} and has no exception`);
    else if (record.licenseId !== exception.license) problems.add(`${label(record)} is ${record.licenseId} now; its exception is for ${exception.license}`);
    else if (!exception.versions.includes(record.version)) problems.add(`${label(record)}: the exception covers ${exception.versions.join(', ')} only`);
    else if (record.source !== CRATES_IO) problems.add(`${label(record)} comes from ${record.source ?? 'a local path'}, so it may be modified; the exception is for the crates.io copy`);
    else used.add(`${record.name} ${record.version}`);
  }
  for (const e of exceptions) {
    for (const version of e.versions) if (!used.has(`${e.crate} ${version}`)) problems.add(`${e.crate} ${version} is excepted but not in any binary`);
  }
  return [...problems];
}

const LICENSE_FILE = /^(licen[cs]e|copying|copyright|unlicense)/i;
/** How a file name says which licence it holds (`license-mit`, `LICENSE_A2`). */
const NAMED = { MIT: /mit(?!-?0)/i, 'Apache-2.0': /apache|a2$/i, 'BSL-1.0': /boost|bsl/i, 'CC0-1.0': /cc0/i };
const OTHER_LICENSE = /mit|apache|a2|boost|bsl|cc0|unlicense|zlib|bsd/i;

/** The crate's own file for `licenseId` among `files`: the one named for it, else one that names no licence. */
export function licenseFileFor(files, licenseId) {
  const candidates = files.filter((file) => LICENSE_FILE.test(file)).sort(byText);
  return candidates.find((file) => NAMED[licenseId]?.test(file)) ?? candidates.find((file) => !OTHER_LICENSE.test(file)) ?? null;
}

/** A template text with nobody's name in it is no notice: name the crate's authors instead of the placeholder. */
export function withAuthors(text, crate) {
  const holders = (crate.authors ?? []).join(', ') || `the ${crate.name} authors`;
  return [
    `(${label(crate)} is published without a licence file. This is the standard text of the licence it declares;`,
    `authors: ${holders}; source: ${crate.repository ?? `https://crates.io/crates/${crate.name}`})`,
    '',
    text.replace(/^Copyright \(c\) <year> <(?:copyright holders|owner)>\.?$/im, `Copyright (c) ${holders}`),
  ].join('\n');
}

/** The notice text of one record. `readDir`/`read` reach the crate's published source. */
export function noticeText(record, { readDir = readdirSync, read = (file) => readFileSync(file, 'utf8') } = {}) {
  const dir = dirname(record.manifest_path);
  const files = readDir(dir);
  const own = record.found ? null : licenseFileFor(files, record.licenseId);
  const text = record.found ? record.text : own ? read(join(dir, own)) : withAuthors(record.text, record);
  // Apache-2.0 §4(d): a NOTICE file travels with the crate.
  const notices = files.filter((file) => /^notice/i.test(file)).sort(byText).map((file) => read(join(dir, file)));
  return [text, ...notices].map(tidy).join('\n\n');
}

/** The generated section for third-party `records`. */
export function renderSection(records, { exceptions = EXCEPTIONS, textOf = noticeText } = {}) {
  const crates = new Map();
  const texts = new Map();
  for (const record of records) {
    const id = `${label(record)} ${record.licenseId}`;
    const known = crates.get(id);
    if (known) {
      known.artefacts.add(record.artefact);
      continue;
    }
    crates.set(id, { record, artefacts: new Set([record.artefact]) });
    const text = textOf(record);
    const key = `${record.licenseId}\n${text}`;
    if (!texts.has(key)) texts.set(key, { licenseId: record.licenseId, text, users: [] });
    texts.get(key).users.push(record);
  }
  const rows = [...crates].sort(([a], [b]) => byText(a, b));
  const groups = [...texts.values()];
  for (const group of groups) group.users.sort((a, b) => byText(label(a), label(b)));
  groups.sort((a, b) => byText(label(a.users[0]), label(b.users[0])) || byText(a.licenseId, b.licenseId));
  return [
    `${SECTION_START}`,
    'Generated by scripts/crate-notices.mjs from Cargo.lock. Do not edit; run the script again.',
    '',
    'Each line: crate, version, the licence it is used under, and the binaries that contain it.',
    '',
    ...rows.map(([, { record, artefacts }]) => `  ${label(record)}  ${record.licenseId}  (${[...artefacts].join(', ')})`),
    ...groups.flatMap(({ licenseId, text, users }) => [
      '',
      LINE,
      `${licenseId}: ${users.map(label).join(', ')}`,
      ...users.flatMap((user) => exceptionNote(user, exceptions)),
      LINE,
      '',
      text,
    ]),
    '',
  ].join('\n');
}

/** Where to get the source of an excepted crate, which its licence asks us to say. */
function exceptionNote(crate, exceptions) {
  const exception = exceptions.find((e) => e.crate === crate.name);
  if (!exception) return [];
  const authors = crate.authors?.length ? ` Authors: ${crate.authors.join(', ')}.` : '';
  return [
    `${label(crate)}: ${exception.reason}.${authors}`,
    'Its source, exactly as compiled:',
    `https://static.crates.io/crates/${crate.name}/${crate.name}-${crate.version}.crate`,
    `(page: https://crates.io/crates/${crate.name}/${crate.version})`,
  ];
}

/** THIRD_PARTY_NOTICES with its generated section replaced (added when there is none). */
export function withSection(notices, section) {
  const at = notices.indexOf(SECTION_START);
  return `${(at < 0 ? notices : notices.slice(0, at)).trimEnd()}\n\n\n${section}`;
}

/** Third-party records only: a crate of this workspace is ours, any other local path is not known to be. */
export function thirdParty(records, root = REPO_ROOT) {
  const slashes = (path) => path.replaceAll('\\', '/').toLowerCase();
  const ours = `${slashes(root)}/crates/`;
  return records.filter((record) => record.source || !slashes(record.manifest_path).startsWith(ours));
}

function run(command, args) {
  const r = spawnSync(command, args, { cwd: REPO_ROOT, encoding: 'utf8', maxBuffer: 1 << 28, stdio: ['ignore', 'pipe', 'inherit'] });
  if (r.error) throw r.error;
  if (r.status !== 0) throw new Error(`${command} ${args.join(' ')} exited ${r.status}`);
  return r.stdout;
}

/** cargo-about's report for every artefact, as one list of records. */
function collect() {
  const cargoAbout = process.env.CARGO_ABOUT || 'cargo-about';
  const version = run(cargoAbout, ['--version']).trim().split(/\s+/).pop();
  if (version !== CARGO_ABOUT_VERSION) throw new Error(`cargo-about ${version} found, ${CARGO_ABOUT_VERSION} needed: cargo install --locked cargo-about@${CARGO_ABOUT_VERSION}`);
  const tmp = mkdtempSync(join(tmpdir(), 'crate-notices-'));
  try {
    const config = join(tmp, 'about.toml');
    writeFileSync(config, aboutConfig(readFileSync(join(REPO_ROOT, 'scripts', 'crate-licenses.toml'), 'utf8')));
    return ARTEFACTS.flatMap(({ name, crate, targets, args = [] }) => {
      const manifest = join(REPO_ROOT, 'crates', crate, 'Cargo.toml');
      const out = join(tmp, 'report.json');
      run(cargoAbout, ['generate', '--format', 'json', '--locked', '--fail', '-c', config, '-m', manifest, ...targets.flatMap((t) => ['--target', t]), ...args, '-o', out]);
      return recordsOf(JSON.parse(readFileSync(out, 'utf8')), name);
    });
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

function main() {
  const file = join(REPO_ROOT, 'THIRD_PARTY_NOTICES');
  const records = collect();
  const problems = exceptionProblems(records);
  if (problems.length) throw new Error(`crate licence exceptions:\n  - ${problems.join('\n  - ')}`);
  const current = readFileSync(file, 'utf8').replaceAll('\r\n', '\n');
  const next = withSection(current, renderSection(thirdParty(records)));
  if (!process.argv.includes('--check')) writeFileSync(file, next);
  else if (next !== current) throw new Error('THIRD_PARTY_NOTICES does not match Cargo.lock: run node scripts/crate-notices.mjs and commit the result');
  console.log(`crate notices: ok (${ARTEFACTS.length} artefacts, ${records.length} crate uses, ${next.length} characters)`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    main();
  } catch (error) {
    console.error(`::error::${error.message}`);
    process.exit(1);
  }
}
