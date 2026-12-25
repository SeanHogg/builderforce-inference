// Holds THIRD_PARTY_NOTICES' file list to the sources: a file whose header names ggml, llama.cpp or
// ik_llama.cpp is either listed as a port or named below with why it is not one.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { citesUpstream, headerOf, listedPorts, REPO_ROOT } from './notices.mjs';

const CRATES = join(REPO_ROOT, 'crates');
const read = (file) => readFileSync(join(CRATES, file), 'utf8');

/** Files whose header names an upstream project without taking code, tables or layouts from it. */
const MENTIONS_ONLY = {
  'bfi-core/src/cpu/kv.rs': "stores rows in bfi-gguf's Q8_0 block, quantized by simd/act.rs (listed)",
  'bfi-gguf/src/f16.rs': 'converts with the `half` crate',
  'bfi-models/src/kv_cache.rs': 'names the Q8_0 block bfi-gguf implements',
  'bfi-models/src/lora/names.rs': "maps PEFT names to the GGUF file format's tensor names",
  'bfi-models/src/qwen3.rs': "reads the GGUF file format's tensor names",
  'bfi-runtime/src/byte_level.rs': "GPT-2's published byte alphabet; llama.cpp is named as another reader of it",
  'bfi-runtime/src/tokenize.rs': 'points at tokenize/pretok.rs and tokenize/spm.rs (listed)',
  'bfi-server/src/handlers/constraint.rs': "accepts llama.cpp's `grammar` request field",
};

/** Every crate source file, tests left out. */
function sources() {
  return readdirSync(CRATES, { recursive: true })
    .map((file) => file.replaceAll('\\', '/'))
    .filter((file) => /^[^/]+\/src\/.*\.rs$/.test(file) && !/(^|[/_])tests?(\.rs|\/)/.test(file));
}

test('headerOf: the leading comments only', () => {
  assert.equal(headerOf('//! a\r\n\r\n// b\r\nuse x;\r\n// ggml\r\n'), '//! a\n\n// b');
  assert.equal(headerOf('//! only comments'), '//! only comments');
  assert.equal(headerOf('use x;\n'), '');
});

test('citesUpstream: project names, not GGUF metadata keys', () => {
  for (const text of ["ggml's dot", '`ggml_half d`', 'llama.cpp', 'ik_llama.cpp']) assert.equal(citesUpstream(text), true, text);
  for (const text of ['`tokenizer.ggml.model = "llama"`', 'Llama 3', 'GGUF']) assert.equal(citesUpstream(text), false, text);
});

test('listedPorts: the path of each list line', () => {
  assert.deepEqual(listedPorts('- a/src/b.rs   what (ggml)\ntext c.rs\n- a/src/d.rs  x\n'), ['a/src/b.rs', 'a/src/d.rs']);
});

test('regression: THIRD_PARTY_NOTICES lists every file whose header cites an upstream project', () => {
  const listed = listedPorts(readFileSync(join(REPO_ROOT, 'THIRD_PARTY_NOTICES'), 'utf8'));
  assert.equal(new Set(listed).size, listed.length, 'a file is listed twice');
  const citing = sources().filter((file) => citesUpstream(headerOf(read(file))));
  const undecided = citing.filter((file) => !listed.includes(file) && !(file in MENTIONS_ONLY));
  assert.deepEqual(undecided, [], 'list these in THIRD_PARTY_NOTICES, or in MENTIONS_ONLY with the reason');
  for (const file of listed) {
    assert.ok(existsSync(join(CRATES, file)), `THIRD_PARTY_NOTICES lists ${file}, which does not exist`);
    assert.ok(citesUpstream(read(file)), `${file} is listed but names no upstream project`);
    assert.ok(!(file in MENTIONS_ONLY), `${file} is both listed and in MENTIONS_ONLY`);
  }
  assert.deepEqual(Object.keys(MENTIONS_ONLY).filter((file) => !citing.includes(file)), [], 'stale MENTIONS_ONLY entries');
});
