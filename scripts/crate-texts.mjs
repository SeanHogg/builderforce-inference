// Which licence texts each shipped crate brings, for scripts/crate-notices.mjs. cargo-about reports the texts it
// recognises, and those can be the header of a source file or a template. This puts the crate's own licence files
// first, adds the files of code a crate carries inside it (EXTRA_FILES) and the notices in its sources
// (crate-headers.mjs), and takes the licence of a crate published without one from its repository
// (crate-license-texts/). A table entry that no longer matches is a problem.
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { headerOf, isSource, mayCompile, noticesOf, sourceNotices, squeeze } from './crate-headers.mjs';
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

/**
 * Licence files below a crate's root that we need no notice for, and source files with a comment that only looks like
 * one. `file` ending in `/` covers a directory.
 */
export const NOT_SHIPPED = [
  { crate: 'libsqlite3-sys', version: '0.30.1', file: 'sqlcipher/', reason: 'we build the public-domain sqlite3/, not sqlcipher/' },
  { crate: 'ring', version: '0.17.14', file: 'src/polyfill/once_cell/LICENSE-APACHE', reason: 'used under the MIT licence beside it' },
  { crate: 'tree-sitter-swift', version: '0.7.4', file: 'node_modules/', reason: 'npm tools published by mistake, never compiled' },
  { crate: 'ureq', version: '2.12.1', file: 'src/chunked/LICENSE-APACHE', reason: 'used under the MIT licence beside it' },
];

const UPSTREAM_DIR = join(REPO_ROOT, 'scripts', 'crate-license-texts');
/**
 * `{crates, license, repository, commit, path, file, sha256}`: licences read from the commit a crate was published from.
 * `later` says that the repository had none then, and that `commit` is the one that added it.
 */
export const UPSTREAM = JSON.parse(readFileSync(join(UPSTREAM_DIR, 'index.json'), 'utf8'));

export const byText = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
export const label = (crate) => `${crate.name} ${crate.version}`;
const lf = (text) => text.replace(/\r\n?/g, '\n');
/** LF endings, no trailing blanks: the same text from every crate and every checkout. */
export const tidy = (text) => lf(text).replace(/[ \t]+$/gm, '').replace(/^\n+|\n+$/g, '');

const LICENSE_FILE = /^(licen[cs]es?|copying|copyright|unlicense|(mit|apache|bsd|isc|zlib|boost)[-_]licen[cs]e)/i;
/** Files that name more copyright owners, often of code taken from another project. */
const NOTICE_FILE = /^(notice|third[-_]?party)/i;
const baseName = (path) => path.split(/[\\/]/).pop();
const isLicense = (path) => LICENSE_FILE.test(baseName(path)) && !isSource(path);
/** A licence or notice by its name, or any file of a `LICENSES/` directory (the REUSE layout). */
const isLicenseFile = (path) => !isSource(path) && (LICENSE_FILE.test(baseName(path)) || NOTICE_FILE.test(baseName(path)) || /(^|\/)licen[cs]es?\//i.test(path));
/** How a file name says which licence it holds (`license-mit`, `LICENSE_A2`). */
const NAMED = {
  MIT: /mit(?!-?0)/i, 'Apache-2.0': /apache|a2$/i, 'BSL-1.0': /boost|bsl/i, 'CC0-1.0': /cc0/i, Unlicense: /unlicense/i,
  Zlib: /zlib/i, 'BSD-2-Clause': /bsd/i, 'BSD-3-Clause': /bsd/i, ISC: /(?<![a-z])isc(?![a-z])/i,
};
const OTHER_LICENSE = /mit|apache|a2|boost|bsl|cc0|unlicense|zlib|bsd|(?<![a-z])isc(?![a-z])/i;
/** Whether a file name says it holds a licence other than the ones we use the crate under. */
const isUnchosen = (file, licenseIds) => OTHER_LICENSE.test(file) && !licenseIds.some((id) => NAMED[id]?.test(file));

/** The crate's own file for `licenseId` among `files`: the one named for it, else one that names no licence. */
export function licenseFileFor(files, licenseId) {
  const candidates = files.filter((file) => LICENSE_FILE.test(file)).sort(byText);
  return candidates.find((file) => NAMED[licenseId]?.test(file)) ?? candidates.find((file) => !OTHER_LICENSE.test(file)) ?? null;
}

const PLACEHOLDER = /[<[{](?:years?|yyyy|dates?|copyright notice|full ?names?|names?(?: of [\w ]+)?|(?:copyright )?(?:owners?|holders?)|organi[sz]ation|authors?)[>\]}]|4-digit year/i;
/** The one line of Apache-2.0 that has placeholders itself: its appendix says how to apply the licence. */
const APACHE_APPENDIX = /^\s*Copyright [[{]yyyy[\]}] [[{]name of copyright owner[\]}]\s*$/;
/** The lines of a notices file where a licence template still waits for a name or a year. */
export const placeholdersIn = (text) => text.split('\n').filter((line) => PLACEHOLDER.test(line) && !APACHE_APPENDIX.test(line));

/** A template text, which has a placeholder for a copyright line: say whose crate it is, and make up no such line. */
export function withAuthors(text, crate) {
  const authors = (crate.authors ?? []).join(', ');
  return [
    `(The package ${label(crate)} has no licence file. This is the standard text of the licence it declares.`,
    `${authors ? `Authors, by the package: ${authors}` : 'The package names no authors'}. Source: ${crate.repository ?? `https://crates.io/crates/${crate.name}`})`,
    '',
    text.replace(/^Copyright \(c\) <year> <(?:copyright holders|owner)>\.?(?: *All rights reserved\.?)?[ \t\r]*\n+/im, ''),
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

/** Every file below `dir`, as `/`-separated relative paths. */
function listFiles(dir) {
  return readdirSync(dir, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => relative(dir, join(entry.parentPath, entry.name)).replaceAll('\\', '/'));
}

const repositoryNote = (entry) => `licence from ${entry.repository}/blob/${entry.commit}/${entry.path}${entry.later ? `, added after this version was published${entry.see ? `; see also ${entry.see} there` : ''}` : ''}`;
const sourceNote = ({ files, statement }) => `notice in its ${files[0]}${files.length > 1 ? ` and ${files.length - 1} more` : ''}${statement ? `; ${statement}` : ''}`;

const covers = (entry, file) => (entry.file.endsWith('/') ? file.startsWith(entry.file) : file === entry.file);

/**
 * The records with their final texts, and what is wrong with the tables. Per artefact, crate and licence: the
 * crate's own licence file, else its repository's, else the declared licence with the authors' names. Per artefact
 * and crate: its other licence and notice files, except of a licence we do not use it under, and the notices in its
 * sources. Each crate's directory is listed once.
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
    const isUnused = (file) => unused.some((entry) => covers(entry, file));
    const sources = files.filter(mayCompile).sort(byText);
    const notNotices = sources.filter((file) => isUnused(file) && noticesOf(read(join(dir, file)), file).length);
    for (const [entries, found] of [[extras, [...listed]], [unused, [...listed, ...notNotices]]]) {
      for (const entry of entries) {
        if (!found.some((file) => covers(entry, file))) problems.push(`${name} has no ${entry.file} any more, or no notice in it: update scripts/crate-texts.mjs`);
      }
    }
    const nested = new Set([...listed, ...notNotices].map(readOwn));
    for (const file of root.filter(isLicenseFile)) nested.delete(readOwn(file));
    const inSources = sourceNotices(sources.filter((file) => !isUnused(file)).map((file) => [file, read(join(dir, file))]));
    for (const file of inSources.unknown) {
      problems.push(`${name}: ${file} has a notice of a licence that LICENSES in scripts/crate-headers.mjs does not list: add the licence there, or, when the comment is no licence notice, the file to NOT_SHIPPED in scripts/crate-texts.mjs with the reason`);
    }
    const fromRepository = upstream.filter((entry) => entry.crates.includes(name));
    if (fromRepository.length && root.some(isLicense)) problems.push(`${name} has its own licence file: remove it from crate-license-texts/index.json`);

    const own = { readDir: () => root, read };
    const licenseIds = uses.map((use) => use.licenseId);
    const rootFiles = root.filter((file) => isLicenseFile(file) && !isUnchosen(file, licenseIds)).sort(byText).map((file) => ({ file, text: readOwn(file) }));
    const printed = [];
    for (const group of Map.groupBy(uses, (use) => `${use.artefact}\n${use.licenseId}`).values()) {
      const [first] = group;
      const reported = group.filter((use) => use.found && !nested.has(tidy(use.text)));
      const whole = reported.filter((use) => !isSource(use.sourcePath ?? ''));
      const headers = reported.filter((use) => !whole.includes(use)).map((use) => ({ ...use, text: headerOf(use.text, use.sourcePath) }));
      const repository = fromRepository.filter((entry) => entry.license === first.licenseId);
      const texts = [...whole];
      if (!texts.length && licenseFileFor(root, first.licenseId)) texts.push({ ...first, found: false });
      if (!texts.length) texts.push(...repository.map((entry) => ({ ...first, found: true, text: upstreamTexts.get(entry), note: repositoryNote(entry) })));
      texts.push(...headers.filter((use) => !texts.length || !inSources.texts.has(squeeze(use.text))));
      if (!texts.length) texts.push({ ...first, found: false });
      printed.push(...texts.map((use, i) => ({ ...use, text: i ? tidy(use.text) : noticeText(use, own) })));
    }
    out.push(...printed);
    const printedText = printed.map((use) => squeeze(use.text)).join('\n');
    const unprinted = rootFiles.filter(({ text }) => !printedText.includes(squeeze(text)));
    for (const artefact of new Set(uses.map((use) => use.artefact))) {
      out.push(...unprinted.map(({ file, text }) => ({ ...uses[0], artefact, text, note: `its ${file}` })));
      out.push(...inSources.notices.map((notice) => ({ ...uses[0], artefact, licenseId: notice.license, text: notice.text, note: sourceNote(notice) })));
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
