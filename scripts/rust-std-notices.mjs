#!/usr/bin/env node
// Adds the notices of the Rust standard library to THIRD_PARTY_NOTICES. Every binary links the library of the
// toolchain that built it, so each job that builds one runs this before its cargo build:
//
//   node scripts/rust-std-notices.mjs add [toolchain ...]   from `default` (rustc) and any named toolchain
//   node scripts/rust-std-notices.mjs collect <dir>         a publish job: take the file its build jobs uploaded
//
// The text is the toolchain's own share/doc/rust/COPYRIGHT-library.html, so a new stable never fails this. The
// result is not committed: `crate-notices.mjs --check` compares the committed file, and runs before `add`.
import { spawnSync } from 'node:child_process';
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { REPO_ROOT } from './notices.mjs';

const RULE = '='.repeat(78);
const LINE = '-'.repeat(78);
/** The lines around the added section. Readers find it by these (Builderforce.ai's vendoring scripts do), not by its heading. */
export const STD_BEGIN = '[[ begin: Rust standard library notices ]]';
export const STD_END = '[[ end: Rust standard library notices ]]';
const HEADING = 'Copyright notices for The Rust Standard Library';
/** Rust 1.95 gives 400,000 characters of notices. Far fewer means the file lost its texts. */
const MIN_CHARS = 100_000;

const ENTITIES = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' };
/** Character references as characters. Throws on a name it does not know, so nothing is printed half converted. */
export function decode(html) {
  return html.replace(/&(?:#x([0-9a-f]+)|#(\d+)|(\w+));/gi, (all, hex, dec, name) => {
    if (name === undefined) return String.fromCodePoint(hex ? parseInt(hex, 16) : Number(dec));
    if (!(name in ENTITIES)) throw new Error(`unknown HTML entity ${all}`);
    return ENTITIES[name];
  });
}

/** The tags of the page. Any other `<…>` is text that was not escaped, such as `<Ann@x.org>`, and would be dropped as a tag. */
const TAG = /^<(?:!doctype html|\/?(?:html|head|title|meta|body|h[1-6]|p|div|details|summary|br|ul|ol|li|a|b|i|em|strong|code|pre)(?:\s+[a-z-]+(?:="[^"<>]*")?)*\s*\/?)>$/i;
/** Throws on a `<` that starts no known tag: the parser below, and the check for lost notices, would both miss its text. */
function checkTags(html) {
  for (const [tag] of html.matchAll(/<[a-z/!][^>]*>?/gi)) if (!TAG.test(tag)) throw new Error(`not a known HTML tag: ${tag.slice(0, 80)}`);
  return html;
}

/** Markup without its tags. */
const untag = (html) => html.replace(/<[a-z/!][^>]*>/gi, '');
const squeeze = (text) => text.replace(/\s+/g, ' ').trim();
const PRE = /<pre\b[^>]*>([\s\S]*?)<\/pre>/gi;
const body = (html) => checkTags(html).replaceAll('\r\n', '\n').replace(/^[\s\S]*?<body\b[^>]*>/i, '');

/** Licence texts, each different one once. Equal means equal after whitespace normalization. */
export class Texts {
  #numbers = new Map();
  list = [];

  /** The number of `text`, which is added when it is new. */
  number(text) {
    const key = squeeze(text);
    if (!this.#numbers.has(key)) this.#numbers.set(key, this.list.push(text.replace(/[ \t]+$/gm, '').replace(/^\n+|\n+$/g, '')));
    return this.#numbers.get(key);
  }
}

/** The page as plain text: one line per block, list items indented, and each licence text as its number in `texts`. */
export function toText(html, texts) {
  let depth = 0;
  return decode(untag(
    body(html)
      .replace(PRE, (_, text) => `<p>licence text ${texts.number(decode(untag(text)))}</p>`)
      .replace(/\s+/g, ' ')
      .replace(/<(\/?)(\w+)[^>]*>/g, (tag, close, name) => {
        if (/^[uo]l$/i.test(name)) depth += close ? -1 : 1;
        else if (/^li$/i.test(name)) return close ? '\n' : `\n${'  '.repeat(depth - 1)}- `;
        else if (/^h\d$/i.test(name)) return close ? '\n' : '\n\n';
        else if (!/^(p|div|details|summary|br)$/i.test(name)) return '';
        return '\n';
      }),
  )).replace(/[ \t]+$/gm, '').replace(/^ (?! *- )/gm, '').replace(/\n{3,}/g, '\n\n').trim();
}

/** Every different line of the page that names a copyright, and every licence text, that `text` does not contain. */
export function lost(html, text) {
  const lines = new Set(text.split('\n').map(squeeze));
  const whole = squeeze(text);
  // A line of the page ends where its block does, also when the next block follows on the same line.
  const plain = decode(untag(body(html).replace(/<\/(p|pre|div|li|h\d|summary)>/gi, '\n')));
  return [
    ...new Set(plain.split('\n').filter((line) => /copyright/i.test(line)).map(squeeze).filter((line) => !lines.has(line))),
    ...[...new Set([...body(html).matchAll(PRE)].map(([, block]) => block))].map((block) => squeeze(decode(untag(block)))).filter((block) => !whole.includes(block)),
  ];
}

/** The section for `toolchains` (`{version, html}`), which share one list of texts. Throws when a page is not usable. */
export function renderStd(toolchains, { minChars = MIN_CHARS } = {}) {
  const texts = new Texts();
  const pages = toolchains.map(({ version, html }) => {
    if (!squeeze(untag(body(html))).startsWith(HEADING)) throw new Error(`${version}: COPYRIGHT-library.html has no heading "${HEADING}"`);
    if (html.length < minChars) throw new Error(`${version}: COPYRIGHT-library.html has ${html.length} characters, at least ${minChars} expected`);
    return `${LINE}\n${version}\n${LINE}\n\n${toText(html, texts)}\n`;
  });
  const section = [
    STD_BEGIN,
    `${RULE}\nRust standard library\n${RULE}\n`,
    'The library of the toolchain that compiled the binary, from its share/doc/rust/COPYRIGHT-library.html. Each',
    'different licence text is printed once, after the lists that refer to it by number.',
    '',
    ...pages,
    ...texts.list.map((text, i) => `${LINE}\nlicence text ${i + 1}\n${LINE}\n\n${text}\n`),
    `${STD_END}\n`,
  ].join('\n');
  for (const { version, html } of toolchains) {
    const missing = lost(html, section);
    if (missing.length) throw new Error(`${version}: ${missing.length} notices would be lost, the first: ${missing[0].slice(0, 200)}`);
  }
  return section;
}

/**
 * `{rest, section}` of a notices file: the text around the marked section, and the section with its marker lines.
 * `section` is null when the file has neither marker; one alone, a repeated one or a wrong order throws.
 */
export function splitStd(notices) {
  const lines = notices.replaceAll('\r\n', '\n').split('\n');
  const at = (marker) => lines.flatMap((line, i) => (line === marker ? [i] : []));
  const [begins, ends] = [at(STD_BEGIN), at(STD_END)];
  if (!begins.length && !ends.length) return { rest: lines.join('\n'), section: null };
  if (begins.length !== 1 || ends.length !== 1 || ends[0] < begins[0]) {
    throw new Error(`the Rust standard library section needs one begin marker and one end marker after it; found ${begins.length} and ${ends.length}`);
  }
  return {
    rest: [...lines.slice(0, begins[0]), ...lines.slice(ends[0] + 1)].join('\n'),
    section: lines.slice(begins[0], ends[0] + 1).join('\n'),
  };
}

/** `notices` with `section` at its end, in place of an earlier one. */
export function withStd(notices, section) {
  const text = `${splitStd(notices).rest.trimEnd()}\n\n\n${section}`;
  splitStd(text); // a marker inside a licence text would mislead every reader
  return text;
}

/** `text` of the file `name`; throws when a build did not add the section to it. */
export function requireStd(name, text) {
  if (!splitStd(text).section) throw new Error(`${name} has no Rust standard library section: its job did not run rust-std-notices.mjs add`);
  return text;
}

/** The one text of the `files` ([name, text]) that the build jobs of a release uploaded. */
export function sameNotices(files) {
  if (!files.length) throw new Error('no THIRD_PARTY_NOTICES from the build jobs');
  const [[first, text]] = files;
  for (const [name, other] of files) {
    if (requireStd(name, other) !== text) throw new Error(`${first} and ${name} differ, so their jobs built with different toolchains: run all jobs again`);
  }
  return text;
}

function rustc(toolchain, ...args) {
  const r = spawnSync('rustc', [...(toolchain === 'default' ? [] : [`+${toolchain}`]), ...args], { cwd: REPO_ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] });
  if (r.error) throw r.error;
  if (r.status !== 0) throw new Error(`rustc ${args.join(' ')} of the ${toolchain} toolchain exited ${r.status}`);
  return r.stdout.trim();
}

function pageOf(toolchain) {
  const version = rustc(toolchain, '--version');
  const file = join(rustc(toolchain, '--print', 'sysroot'), 'share', 'doc', 'rust', 'COPYRIGHT-library.html');
  if (!existsSync(file)) throw new Error(`${version} has no ${file}: the binary would ship without the notices of its standard library`);
  return { version, html: readFileSync(file, 'utf8') };
}

function main([command, ...args]) {
  const target = join(REPO_ROOT, 'THIRD_PARTY_NOTICES');
  if (command === 'add') {
    const section = renderStd((args.length ? args : ['default']).map(pageOf));
    writeFileSync(target, withStd(readFileSync(target, 'utf8'), section));
    console.log(`Rust standard library notices: ${Buffer.byteLength(section)} bytes added (${section.split('\n').filter((line) => /^rustc /.test(line)).join('; ')})`);
  } else if (command === 'collect' && args.length === 1) {
    const files = readdirSync(args[0], { recursive: true }).filter((file) => /(^|[\\/])THIRD_PARTY_NOTICES$/.test(file)).sort();
    writeFileSync(target, sameNotices(files.map((file) => [file, readFileSync(join(args[0], file), 'utf8')])));
    console.log(`THIRD_PARTY_NOTICES: the one of ${files.length} build job(s)`);
  } else {
    throw new Error('usage: rust-std-notices.mjs add [toolchain ...] | collect <dir>');
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    main(process.argv.slice(2));
  } catch (error) {
    console.error(`::error::${error.message}`);
    process.exit(1);
  }
}
