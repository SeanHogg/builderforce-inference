#!/usr/bin/env node
// Writes the crate section of THIRD_PARTY_NOTICES: every Rust crate compiled into a binary we ship, with its
// licence text. Never edit that section by hand.
//
//   node scripts/crate-notices.mjs           rewrite the section
//   node scripts/crate-notices.mjs --check   fail when it is not what Cargo.lock gives (CI)
//
// cargo-about resolves each artefact's own features and targets and fails on a licence that
// scripts/crate-licenses.toml does not accept; crate-texts.mjs picks the texts. Its version is pinned (CARGO_ABOUT_VERSION; CI installs it with
// .github/actions/crate-notices). CARGO_ABOUT names the executable when it is not on PATH.
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { byText, completeTexts, label, placeholdersIn } from './crate-texts.mjs';
import { REPO_ROOT } from './notices.mjs';

export const CARGO_ABOUT_VERSION = '0.9.3';

const MAC = ['aarch64-apple-darwin', 'x86_64-apple-darwin'];
const WINDOWS = 'x86_64-pc-windows-msvc';
const LINUX = 'x86_64-unknown-linux-gnu';
const WASM = 'wasm32-unknown-unknown';

/** Every Rust binary we ship, with the targets and features its workflow builds. */
export const ARTEFACTS = [
  { name: 'bfi', crate: 'bfi', targets: [WINDOWS, ...MAC, LINUX], args: ['--features', 'webgpu'] }, // cli-release.yml; synapse.yml bundles the same build
  { name: 'bf-context', crate: 'bf-context', targets: [WINDOWS, ...MAC, LINUX] }, // cli-release.yml
  { name: 'bf-teach-helper', crate: 'bf-teach', targets: [WINDOWS, ...MAC] }, // cli-release.yml, no Linux asset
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

/** cargo-about's configuration: the accepted list, plus one section per exception. */
export function aboutConfig(base, exceptions = EXCEPTIONS) {
  return [base.trimEnd(), ...exceptions.map((e) => `\n[${e.crate}]\naccepted = ["${e.license}"]`)].join('\n') + '\n';
}

/** One record per crate and licence text of a cargo-about JSON report. `found` is false when it fell back to a template text. */
export function recordsOf(report, artefact) {
  return report.licenses.flatMap((license) =>
    license.used_by.map(({ crate }) => ({ ...crate, artefact, licenseId: license.id, text: license.text, sourcePath: license.source_path, found: Boolean(license.source_path) })),
  );
}

const cratesIn = (tree) => new Set([...tree.matchAll(/^(\S+) v(\S+)/gm)].map(([, name, version]) => label({ name, version })));

/**
 * The records of an artefact without the crates that only other platforms build. cargo-about takes all targets at once,
 * and then also follows a dependency of one target into a crate that only another one needs. Throws when it does not
 * report a crate that is built in. A crate that only macros use is in neither tree, and stays.
 *
 * @param {{ built: string, any: string }} trees  From `cargoTree`.
 */
export function builtRecords(records, trees) {
  const [built, any, reported] = [cratesIn(trees.built), cratesIn(trees.any), new Set(records.map(label))];
  const missing = [...built].filter((crate) => !reported.has(crate));
  if (!built.size || missing.length) throw new Error(`cargo-about does not report ${missing.join(', ') || 'any crate'}, which cargo builds in`);
  return records.filter((record) => built.has(label(record)) || !any.has(label(record)));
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

/** The generated section for third-party `records`: every different text of a crate, equal texts once. */
export function renderSection(records, { exceptions = EXCEPTIONS, textOf = (record) => record.text } = {}) {
  const crates = new Map();
  const texts = new Map();
  for (const record of records) {
    const id = `${label(record)} ${record.licenseId}`;
    if (!crates.has(id)) crates.set(id, { record, artefacts: new Set() });
    crates.get(id).artefacts.add(record.artefact);
    const text = textOf(record);
    const key = `${record.licenseId}\n${text}`;
    if (!texts.has(key)) texts.set(key, { licenseId: record.licenseId, text, users: [] });
    const { users } = texts.get(key);
    if (!users.some((user) => label(user) === label(record))) users.push(record);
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
      ...users.flatMap((user) => [...(user.note ? [`${label(user)}: ${user.note}`] : []), ...exceptionNote(user, exceptions)]),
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

/**
 * What `cargo tree` prints for the package `crate` with the feature flags in `args`, in the workspace at `cwd`: `built`
 * for `targets`, `any` for every platform. Without the crates that only a build script, a test or a macro needs: they are
 * not in the binary, and cargo picks those of a macro for the machine it runs on.
 */
export function cargoTree({ crate, targets, args = [] }, { cwd = REPO_ROOT, exec = run } = {}) {
  const tree = (target) => exec('cargo', ['tree', '--locked', '--edges', 'normal,no-proc-macro', '--prefix', 'none', '--format', '{p}', '-p', crate, '--target', target, ...args], cwd);
  return { built: targets.map(tree).join('\n'), any: tree('all') };
}

function run(command, args, cwd = REPO_ROOT) {
  const r = spawnSync(command, args, { cwd, encoding: 'utf8', maxBuffer: 1 << 28, stdio: ['ignore', 'pipe', 'inherit'] });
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
    return ARTEFACTS.flatMap((artefact) => {
      const { name, crate, targets, args = [] } = artefact;
      const manifest = join(REPO_ROOT, 'crates', crate, 'Cargo.toml');
      const out = join(tmp, 'report.json');
      run(cargoAbout, ['generate', '--format', 'json', '--locked', '--fail', '-c', config, '-m', manifest, ...targets.flatMap((t) => ['--target', t]), ...args, '-o', out]);
      return builtRecords(recordsOf(JSON.parse(readFileSync(out, 'utf8')), name), cargoTree(artefact));
    });
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

function main() {
  const file = join(REPO_ROOT, 'THIRD_PARTY_NOTICES');
  const collected = collect();
  const { records, problems } = completeTexts(thirdParty(collected));
  problems.unshift(...exceptionProblems(collected));
  if (problems.length) throw new Error(`crate licences:\n  - ${problems.join('\n  - ')}`);
  const current = readFileSync(file, 'utf8').replaceAll('\r\n', '\n');
  const next = withSection(current, renderSection(records));
  const unfilled = placeholdersIn(next);
  if (unfilled.length) throw new Error(`THIRD_PARTY_NOTICES has template lines without a name: ${unfilled.join(' | ')}`);
  if (!process.argv.includes('--check')) writeFileSync(file, next);
  else if (next !== current) throw new Error('THIRD_PARTY_NOTICES does not match Cargo.lock: run node scripts/crate-notices.mjs and commit the result');
  console.log(`crate notices: ok (${ARTEFACTS.length} artefacts, ${records.length} crate texts, ${next.length} characters)`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    main();
  } catch (error) {
    console.error(`::error::${error.message}`);
    process.exit(1);
  }
}
