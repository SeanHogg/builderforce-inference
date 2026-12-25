// Holds THIRD_PARTY_NOTICES' file list to the sources: a file with a comment naming ggml, llama.cpp,
// ik_llama.cpp or PrismML is either listed as a port or named below with why it is not one.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { citesUpstream, commentsOf, listedPorts, REPO_ROOT } from './notices.mjs';

const CRATES = join(REPO_ROOT, 'crates');
const read = (file) => readFileSync(join(CRATES, file), 'utf8');

/** Files that name an upstream project without taking code, tables or layouts from it. When unsure, list the file instead. */
const MENTIONS_ONLY = {
  'bfi-core/src/backend.rs': 'the Backend trait; its docs name the llama.cpp conventions callers use',
  'bfi-core/src/cpu/gemv.rs': 'takes the GGUF type id as `ggml_id`',
  'bfi-core/src/cpu/gemv_kernel.rs': 'takes the GGUF type id as `ggml_id`',
  'bfi-core/src/cpu/rope_angles.rs': 'the RoPE formula; names which of its two pairings llama.cpp calls NEOX',
  'bfi-core/src/dtype.rs': 'names the GGUF type ids',
  'bfi-core/src/gpu_kernels.rs': 'takes the GGUF type id as `ggml_type`',
  'bfi-engine/src/loader.rs': 'names the Q8_0 block bfi-gguf implements',
  'bfi-gguf/src/lib.rs': 'points at types/ (listed)',
  'bfi-models/src/header_shape.rs': "the same block limit as llama.cpp's loader",
  'bfi-models/src/weights.rs': 'why an unread bias tensor is refused',
  'bfi-runtime/src/engine/generate.rs': 'its output is compared with llama.cpp',
  'bfi-server/src/handlers/requests.rs': "accepts llama.cpp's `grammar` request field",
  'bfi-web/src/lib.rs': 'names the publisher of the Bonsai models',
  'bfi-core/src/cpu/kv.rs': "stores rows in bfi-gguf's Q8_0 block, quantized by simd/act.rs (listed)",
  'bfi-gguf/src/f16.rs': 'converts with the `half` crate',
  'bfi-models/src/kv_cache.rs': 'names the Q8_0 block bfi-gguf implements',
  'bfi-models/src/lora/names.rs': "maps PEFT names to the GGUF file format's tensor names",
  'bfi-models/src/qwen3.rs': "reads the GGUF file format's tensor names",
  'bfi-runtime/src/byte_level.rs': "GPT-2's published byte alphabet; llama.cpp is named as another reader of it",
  'bfi-server/src/handlers/constraint.rs': "accepts llama.cpp's `grammar` request field",
};

/** Every crate source file, tests left out. */
function sources() {
  return readdirSync(CRATES, { recursive: true })
    .map((file) => file.replaceAll('\\', '/'))
    .filter((file) => /^[^/]+\/src\/.*\.rs$/.test(file) && !/(^|[/_])tests?(\.rs|\/)/.test(file));
}

test('regression: commentsOf sees a comment beside a function, not only the header', () => {
  // regression: kernels/bytes.rs names the PrismML function it follows at line 155, and only headers were read.
  assert.equal(commentsOf('//! a\r\nuse x;\r\nfn f() {} // ggml\r\n'), '//! a\n// ggml');
  assert.equal(commentsOf('use ggml;\n'), '');
});

test('citesUpstream: project names, not GGUF metadata keys', () => {
  for (const text of ["ggml's dot", '`ggml_half d`', 'llama.cpp', 'ik_llama.cpp', 'PrismML `dequantize_row_q1_0`']) assert.equal(citesUpstream(text), true, text);
  for (const text of ['`tokenizer.ggml.model = "llama"`', 'Llama 3', 'GGUF']) assert.equal(citesUpstream(text), false, text);
});

test('listedPorts: the path of each list line', () => {
  assert.deepEqual(listedPorts('- a/src/b.rs   what (ggml)\ntext c.rs\n- a/src/d.rs  x\n'), ['a/src/b.rs', 'a/src/d.rs']);
});

test('regression: THIRD_PARTY_NOTICES lists every file with a comment that cites an upstream project', () => {
  const listed = listedPorts(readFileSync(join(REPO_ROOT, 'THIRD_PARTY_NOTICES'), 'utf8'));
  assert.equal(new Set(listed).size, listed.length, 'a file is listed twice');
  const citing = sources().filter((file) => citesUpstream(commentsOf(read(file))));
  const undecided = citing.filter((file) => !listed.includes(file) && !(file in MENTIONS_ONLY));
  assert.deepEqual(undecided, [], 'list these in THIRD_PARTY_NOTICES, or in MENTIONS_ONLY with the reason');
  for (const file of listed) {
    assert.ok(existsSync(join(CRATES, file)), `THIRD_PARTY_NOTICES lists ${file}, which does not exist`);
    assert.ok(citesUpstream(read(file)), `${file} is listed but names no upstream project`);
    assert.ok(!(file in MENTIONS_ONLY), `${file} is both listed and in MENTIONS_ONLY`);
  }
  assert.deepEqual(Object.keys(MENTIONS_ONLY).filter((file) => !citing.includes(file)), [], 'stale MENTIONS_ONLY entries');
});
