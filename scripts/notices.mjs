// The files every shipped copy of bfi carries: our MIT licence, the notices of the projects its kernels are
// ported from (the MIT licence of each requires both in every copy), and how to attribute. No dependencies, so the
// npm publish step and the Synapse build (app/scripts/lib.mjs) share this one list.
import { copyFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const BFI_NOTICES = ['LICENSE', 'THIRD_PARTY_NOTICES', 'NOTICE.md'];

export const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');

/** Copy the files from `from` (the repository root) into the existing directory `to`; throws when one is missing. */
export function copyNotices(to, from = REPO_ROOT) {
  for (const name of BFI_NOTICES) copyFileSync(join(from, name), join(to, name));
}

/** Every `//` comment of a source file, one per line: a port is often named beside one function, not in the header. */
export function commentsOf(source) {
  return [...source.matchAll(/\/\/.*/g)].map(([comment]) => comment).join('\n');
}

/** Whether text names an upstream project. GGUF's own metadata keys (`tokenizer.ggml.model`) do not count. */
export function citesUpstream(text) {
  return /\bggml|llama\.cpp|PrismML/.test(text.replaceAll('tokenizer.ggml.', ''));
}

/** The `crates/`-relative paths in THIRD_PARTY_NOTICES' file list (`- <path>  <what>`). */
export function listedPorts(notices) {
  return [...notices.matchAll(/^- (\S+\.rs)\s/gm)].map((m) => m[1]);
}
