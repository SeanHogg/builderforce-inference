// The two files every shipped copy of bfi carries: our MIT licence, and the notices of the projects its
// kernels are ported from. The MIT licence of each requires them in every copy. No dependencies, so the
// npm publish step and the Synapse build (app/scripts/lib.mjs) share this one list.
import { copyFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const BFI_NOTICES = ['LICENSE', 'THIRD_PARTY_NOTICES'];

export const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');

/** Copy both files from `from` (the repository root) into the existing directory `to`; throws when one is missing. */
export function copyNotices(to, from = REPO_ROOT) {
  for (const name of BFI_NOTICES) copyFileSync(join(from, name), join(to, name));
}

/** The leading comment block of a source file: every line before the first line of code. */
export function headerOf(source) {
  const lines = source.split(/\r?\n/);
  const end = lines.findIndex((line) => !/^\s*(\/\/.*)?$/.test(line));
  return (end < 0 ? lines : lines.slice(0, end)).join('\n');
}

/** Whether text names an upstream project. GGUF's own metadata keys (`tokenizer.ggml.model`) do not count. */
export function citesUpstream(text) {
  return /\bggml|llama\.cpp/.test(text.replaceAll('tokenizer.ggml.', ''));
}

/** The `crates/`-relative paths in THIRD_PARTY_NOTICES' file list (`- <path>  <what>`). */
export function listedPorts(notices) {
  return [...notices.matchAll(/^- (\S+\.rs)\s/gm)].map((m) => m[1]);
}
