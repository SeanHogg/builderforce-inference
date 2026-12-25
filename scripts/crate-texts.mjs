// Which licence texts each shipped crate brings, for scripts/crate-notices.mjs. cargo-about reports the texts it
// recognises, and those can be the header of a source file or a template. This puts the crate's own licence files
// first, adds the files of code a crate carries inside it (EXTRA_FILES), and takes the licence of a crate published
// without one from its repository (crate-license-texts/). A table entry that no longer matches is a problem.
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { REPO_ROOT } from './notices.mjs';

/** Licence files below a crate's root whose code is compiled in: another project's source inside the crate. */
export const EXTRA_FILES = [
  { crate: 'minijinja', version: '2.24.0', file: 'src/vendor/self_cell/LICENSE', license: 'Apache-2.0' },
  { crate: 'regex-syntax', version: '0.8.11', file: 'src/unicode_tables/LICENSE-UNICODE', license: 'Unicode-DFS-2016' },
  { crate: 'ring', version: '0.17.14', file: 'src/polyfill/once_cell/LICENSE-MIT', license: 'MIT' },
  { crate: 'ring', version: '0.17.14', file: 'third_party/fiat/LICENSE', license: 'Apache-2.0' },
  { crate: 'tracing-core', version: '0.1.36', file: 'src/spin/LICENSE', license: 'MIT' },
  { crate: 'tree-sitter', version: '0.25.10', file: 'src/unicode/LICENSE', license: 'ICU' },
  { crate: 'ureq', version: '2.12.1', file: 'src/chunked/LICENSE-MIT', license: 'MIT' },
];

/** Licence files below a crate's root that we need no notice for. `file` ending in `/` covers a directory. */
export const NOT_SHIPPED = [
  { crate: 'libsqlite3-sys', version: '0.30.1', file: 'sqlcipher/LICENSE', reason: 'we build the public-domain sqlite3/, not sqlcipher/' },
  { crate: 'ring', version: '0.17.14', file: 'src/polyfill/once_cell/LICENSE-APACHE', reason: 'used under the MIT licence beside it' },
  { crate: 'tree-sitter-swift', version: '0.7.4', file: 'node_modules/', reason: 'npm tools published by mistake, never compiled' },
  { crate: 'ureq', version: '2.12.1', file: 'src/chunked/LICENSE-APACHE', reason: 'used under the MIT licence beside it' },
];

const UPSTREAM_DIR = join(REPO_ROOT, 'scripts', 'crate-license-texts');
/** `{crates, license, repository, commit, path, file, sha256}`: licences read from the commit a crate was published from. */
export const UPSTREAM = JSON.parse(readFileSync(join(UPSTREAM_DIR, 'index.json'), 'utf8'));

const byText = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
export const label = (crate) => `${crate.name} ${crate.version}`;
const lf = (text) => text.replace(/\r\n?/g, '\n');
/** LF endings, no trailing blanks: the same text from every crate and every checkout. */
export const tidy = (text) => lf(text).replace(/[ \t]+$/gm, '').replace(/^\n+|\n+$/g, '');

const LICENSE_FILE = /^(licen[cs]e|copying|copyright|unlicense)/i;
/** Files beside the licence that name more copyright owners, often of code taken from another project. */
const MORE_OWNERS = /^copyright|third[-_]?party/i;
const SOURCE_FILE = /\.(rs|c|cc|cpp|h|hpp|s|js|ts|py)$/i;
const baseName = (path) => path.split(/[\\/]/).pop();
const isLicenseFile = (path) => LICENSE_FILE.test(baseName(path)) && !SOURCE_FILE.test(path);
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

/** The notice at the top of a source file, without comment marks. The whole text when its first comment holds none. */
export function headerOf(source) {
  const text = lf(source).trimStart();
  const comment = /^\/\*([\s\S]*?)\*\//.exec(text)?.[1] ?? /^(?:\/\/.*(?:\n|$))+/.exec(text)?.[0] ?? '';
  return /copyright/i.test(comment) ? tidy(comment.replace(/^[ \t]*\*?[ \t]*(?:\/\/[/!]?)? ?/gm, '')) : text;
}

/** Every file below `dir`, as `/`-separated relative paths. */
function listFiles(dir) {
  return readdirSync(dir, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => relative(dir, join(entry.parentPath, entry.name)).replaceAll('\\', '/'));
}

const covers = (entry, file) => (entry.file.endsWith('/') ? file.startsWith(entry.file) : file === entry.file);

/**
 * The records with their final texts, and what is wrong with the tables. Per artefact, crate and licence: the
 * crate's own licence files, else its repository's, else the declared licence with the authors' names; then the
 * different notices in its source headers, and its COPYRIGHT and THIRD-PARTY files. Each crate's directory is listed once.
 */
export function completeTexts(records, options = {}) {
  const {
    list = listFiles, read = (file) => readFileSync(file, 'utf8'), extra = EXTRA_FILES, notShipped = NOT_SHIPPED,
    upstream = UPSTREAM, readUpstream = (file) => readFileSync(join(UPSTREAM_DIR, file), 'utf8'),
  } = options;
  const problems = [];
  const upstreamTexts = new Map(upstream.map((entry) => {
    const text = lf(readUpstream(entry.file));
    if (createHash('sha256').update(text).digest('hex') !== entry.sha256) problems.push(`crate-license-texts/${entry.file} is not the text of its sha256 in index.json`);
    return [entry, text];
  }));
  const crates = Map.groupBy(records, label);
  const out = [];
  for (const [name, uses] of crates) {
    const dir = dirname(uses[0].manifest_path);
    const files = list(dir);
    const root = files.filter((file) => !file.includes('/'));
    const readOwn = (file) => tidy(read(join(dir, file)));
    const here = (entry) => `${entry.crate} ${entry.version}` === name;
    const [extras, unused] = [extra.filter(here), notShipped.filter(here)];
    const listed = new Set();
    for (const file of files.filter((path) => path.includes('/') && isLicenseFile(path))) {
      if ([...extras, ...unused].some((entry) => covers(entry, file))) listed.add(file);
      else problems.push(`${name} carries ${file}: add it to EXTRA_FILES in scripts/crate-texts.mjs, or to NOT_SHIPPED with the reason`);
    }
    for (const entry of [...extras, ...unused]) {
      if (![...listed].some((file) => covers(entry, file))) problems.push(`${name} has no ${entry.file} any more: update scripts/crate-texts.mjs`);
    }
    const nested = new Set([...listed].map(readOwn));
    for (const file of root.filter(isLicenseFile)) nested.delete(readOwn(file));
    const fromRepository = upstream.filter((entry) => entry.crates.includes(name));
    if (fromRepository.length && root.some(isLicenseFile)) problems.push(`${name} has its own licence file: remove it from crate-license-texts/index.json`);

    const own = { readDir: () => root, read };
    const owners = root.filter((file) => isLicenseFile(file) && MORE_OWNERS.test(file)).sort(byText);
    for (const group of Map.groupBy(uses, (use) => `${use.artefact}\n${use.licenseId}`).values()) {
      const [first] = group;
      const reported = group.filter((use) => use.found && !nested.has(tidy(use.text)));
      const whole = reported.filter((use) => !SOURCE_FILE.test(use.sourcePath ?? ''));
      const headers = reported.filter((use) => !whole.includes(use)).map((use) => ({ ...use, text: headerOf(use.text) }));
      const repository = fromRepository.filter((entry) => entry.license === first.licenseId);
      const texts = [...whole];
      if (!texts.length && licenseFileFor(root, first.licenseId)) texts.push({ ...first, found: false });
      if (!texts.length) texts.push(...repository.map((entry) => ({ ...first, found: true, text: upstreamTexts.get(entry), note: `licence from ${entry.repository}/blob/${entry.commit}/${entry.path}` })));
      texts.push(...headers);
      if (texts.length) texts.push(...owners.map((file) => ({ ...first, found: true, text: readOwn(file) })));
      if (!texts.length) texts.push({ ...first, found: false });
      out.push(...texts.map((use, i) => ({ ...use, text: i ? tidy(use.text) : noticeText(use, own) })));
    }
    for (const artefact of new Set(uses.map((use) => use.artefact))) {
      for (const entry of extras.filter(({ file }) => listed.has(file))) {
        out.push({ ...uses[0], artefact, licenseId: entry.license, text: readOwn(entry.file), note: `licence of code it contains: ${entry.file}` });
      }
    }
  }
  for (const entry of [...extra, ...notShipped]) {
    if (!crates.has(`${entry.crate} ${entry.version}`)) problems.push(`${entry.crate} ${entry.version} (${entry.file}) is in no binary any more: update scripts/crate-texts.mjs`);
  }
  for (const crate of upstream.flatMap((entry) => entry.crates)) {
    if (!crates.has(crate)) problems.push(`${crate} is in no binary any more: update crate-license-texts/index.json`);
  }
  return { records: out, problems: [...new Set(problems)] };
}
