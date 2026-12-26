// The copyright notices inside a crate's source files, for scripts/crate-texts.mjs. cargo-about does not report the
// ones at the top of large files, and code taken from another project often has its licence only there.

const SOURCE_FILE = /\.(rs|c|cc|cpp|cxx|h|hh|hpp|inc|s|asm|m|mm|js|ts|py|pl|cu|cl|wgsl|glsl|metal|hlsl)$/i;
/** Top directories of a crate that no build compiles into a binary. */
const NOT_COMPILED = /^(tests?|benches|examples|fuzz)\//;

/**
 * The licences a source notice may have, the first match counts. An unknown one fails, so this is also the list of
 * what we accept there. `statement` is what the licence asks a binary's documentation to say.
 */
const LICENSES = [
  { id: 'IJG', is: /independent jpeg group/i, statement: 'this software is based in part on the work of the Independent JPEG Group' },
  { id: 'BSD-3-Clause', is: /redistribution and use in source and binary forms[\s\S]*\bneither the name/i },
  { id: 'BSD-2-Clause', is: /redistribution and use in source and binary forms/i },
  { id: 'ISC', is: /permission to use, copy, modify, and\/or distribute this software for any purpose/i },
  { id: 'SunPro', is: /permission to use, copy, modify, and distribute this software is freely granted/i },
  { id: 'Zlib', is: /permission is granted to anyone to use this software for any purpose/i },
  { id: 'BSL-1.0', is: /permission is hereby granted, free of charge, to any person or organi[sz]ation obtaining a copy/i },
  { id: 'MIT', is: /permission is hereby granted, free of charge, to any person obtaining a copy/i },
];
const COPYRIGHT = /copyright|©/i;
const GRANT = /permission is (?:hereby )?granted|permission to use, copy|redistribution and use/i;
/** Languages whose line comments start with `#` or `;`, besides the `//` and block comments of the others. */
const HASH_COMMENTS = /\.(s|asm|py|pl)$/i;

export const squeeze = (text) => text.replace(/\s+/g, ' ').trim();
export const isSource = (path) => SOURCE_FILE.test(path);
/** Whether `path` (relative to the crate) is a source file a build can compile in. */
export const mayCompile = (path) => isSource(path) && !NOT_COMPILED.test(path);

/**
 * A comment's text: no comment marks, no `====` rules, no blank lines around it. A block comment copied into `//` lines
 * leaves its own marks inside: a line that ends in its closing mark, or the `-` of an opening one.
 */
function uncomment(comment) {
  const lines = /^\s*[#;]/.test(comment) ? comment.replace(/^[ \t]*[#;]+!? ?/gm, '') : comment;
  return lines
    .replace(/^\s*\/\*+/, '')
    .replace(/[ \t]*\*+\/[ \t]*$/gm, '')
    .replace(/^[ \t]*\*?[ \t]*(?:\/\/[/!]?)? ?/gm, '')
    .replace(/^[ \t]*(?:-|[=*-]{4,})[ \t]*$/gm, '')
    .replace(/[ \t]+$/gm, '')
    .replace(/\n{3,}/g, '\n\n')
    .replace(/^\n+|\n+$/g, '');
}

/** Every comment of the file `path` that starts a line, a run of line comments being one. */
function commentsIn(source, path) {
  const found = source.match(/^[ \t]*\/\*[\s\S]*?\*\/|(?:^[ \t]*\/\/.*(?:\n|$))+/gm) ?? [];
  return HASH_COMMENTS.test(path) ? [...found, ...(source.match(/(?:^[ \t]*[#;].*(?:\n|$))+/gm) ?? [])] : found;
}

/** The notice at the top of a source file, without comment marks. The whole text when its first comment holds none. */
export function headerOf(source, path = '') {
  const text = source.replace(/\r\n?/g, '\n').trimStart();
  const first = commentsIn(text, path).find((comment) => text.startsWith(comment)) ?? '';
  return COPYRIGHT.test(first) ? uncomment(first) : text;
}

/** The comments of the source file `path` that hold a copyright line and the permission that goes with it. */
export function noticesOf(source, path = '') {
  if (!COPYRIGHT.test(source) || !/permission|redistribution/i.test(source)) return [];
  return commentsIn(source.replace(/\r\n?/g, '\n'), path).map(uncomment).filter((text) => COPYRIGHT.test(text) && GRANT.test(squeeze(text)));
}

/** `text` as its first copyright lines and what follows them. */
function splitHolders(text) {
  const lines = text.split('\n');
  const end = lines.findIndex((line) => !COPYRIGHT.test(line));
  return { holders: lines.slice(0, end < 0 ? lines.length : end), rest: end < 0 ? '' : lines.slice(end).join('\n') };
}

/**
 * The notices of `files` ([path, source]): `{notices: [{license, text, files, statement}], unknown: [path], texts}`.
 * Notices that differ only in their copyright lines are one, with the lines of all. `texts` holds each as it was found.
 */
export function sourceNotices(files) {
  const groups = new Map();
  const unknown = [];
  const texts = new Set();
  for (const [path, source] of files) {
    for (const text of noticesOf(source, path)) {
      const license = LICENSES.find(({ is }) => is.test(squeeze(text)));
      if (!license) {
        unknown.push(path);
        continue;
      }
      texts.add(squeeze(text));
      const { holders, rest } = splitHolders(text);
      const key = squeeze(rest);
      if (!groups.has(key)) groups.set(key, { license, rest, holders: new Set(), files: new Set() });
      const group = groups.get(key);
      holders.forEach((holder) => group.holders.add(holder));
      group.files.add(path);
    }
  }
  const notices = [...groups.values()].map(({ license, rest, holders, files: found }) => ({
    license: license.id, statement: license.statement, files: [...found], text: [...holders, rest].join('\n'),
  }));
  return { notices, unknown, texts };
}
