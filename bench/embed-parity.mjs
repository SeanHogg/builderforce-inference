// Whether bfi embeds a text as llama.cpp does, on the official Qwen3-Embedding 0.6B Q8_0 file
// (.github/workflows/embed-parity.yml).
//
//   texts --out DIR      DIR/texts.json, for the model's own tokenizer (embed-parity-ids.py)
//   run --server EXE --bfi EXE --gguf FILE --float FILE --threads N --out DIR
//
// EXE of --bfi is bfi-runtime's embed_texts example; --float has the same weights as F16. Both
// engines get the text alone, so the end token, the pooling and the norm are each engine's own.
//
// llama.cpp does not apply Unicode NFC, which the model's own tokenizer.json does and bfi must do.
// So llama.cpp is given every text in NFC and bfi the text as it is. The report names the texts for
// which that is another text; bfi's ids are held to tokenizer.json's on the text as it is.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';

import { TEXTS } from './embed-parity-texts.mjs';
import { spawnCapture } from './engines-bench.mjs';
import { postJson } from './local-server.mjs';
import { PORT, withServer } from './parity-llama.mjs';

/** <|endoftext|>: what the model's tokenizer.json appends, and the GGUF's tokenizer.ggml.eos_token_id. */
export const END = 151643;

/** Fixed before the first run. Do not change one to make a run pass. */
export const LIMITS = {
  /** How far a vector's length may be from 1. */
  length: 1e-4,
  /** The least cosine between bfi's vector of a text and llama.cpp's, and the least mean of them. */
  cosine: 0.999,
  meanCosine: 0.9995,
  /** bfi's mean distance (1 - cosine) from the float weights, over llama.cpp's own. */
  floatRatio: 1.5,
  /** The same without the text named `empty`, whose distances can hide those of the others. */
  floatRatioWithoutEmpty: 1.5,
};

const CONTEXT = 8192;
const BFI_LIMIT_MS = 170 * 60_000;

export const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
const length = (v) => Math.sqrt(dot(v, v));
export const cosine = (a, b) => dot(a, b) / (length(a) * length(b));
export const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

/** `a / b`, or null where that is no finite number (`b` is zero, or there was nothing to take it of). */
export const ratio = (a, b) => (Number.isFinite(a / b) ? a / b : null);
/** A distance as a ratio takes it: rounding can put a cosine just over 1, and so its distance just
 *  under zero. What is no finite number is NaN, so that it cannot pass as zero. */
const distance = (d) => (Number.isFinite(d) ? Math.max(d, 0) : NaN);
/** bfi's mean distance from the float weights over llama.cpp's, of `rows`. */
export const floatRatioOf = (rows) => ratio(mean(rows.map((r) => distance(r.bfiFloat))), mean(rows.map((r) => distance(r.llamaFloat))));
const times = (x) => (x === null ? 'n/a' : x.toFixed(2));

/** The most tokens bfi reads of one input of this model, the end token included. */
export const INPUT_LIMIT = 1024;

/** `ids` as bfi reads them when it leaves `cut` tokens of the text out: the end token stays. */
export const keptOf = (ids, cut = 0) => (cut ? [...ids.slice(0, -1 - cut), ids.at(-1)] : ids);

/** llama.cpp's `{ ids, vector, ms }` per text; `ms` is the whole embedding request. A text of
 *  which bfi left `cuts[i]` tokens out is given to it as the ids that are left. */
export const llamaVectors = ({ server, threads }, gguf, texts, cuts) =>
  withServer({ server, threads, context: CONTEXT }, gguf, ['--embedding', '-b', String(CONTEXT), '-ub', String(CONTEXT)], async () => {
    const rows = [];
    for (const [i, text] of texts.entries()) {
      const { tokens } = await postJson(PORT, '/tokenize', { content: text, add_special: true, parse_special: true });
      const ids = keptOf(tokens, cuts[i]);
      const start = performance.now();
      const { data, usage } = await postJson(PORT, '/v1/embeddings', { input: cuts[i] ? ids : text });
      const ms = performance.now() - start;
      if (usage.prompt_tokens !== ids.length) throw new Error(`llama.cpp embedded ${usage.prompt_tokens} tokens, /tokenize gives ${ids.length}`);
      rows.push({ ids, vector: data[0].embedding, ms });
    }
    return rows;
  });

/** The same from bfi, on `threads` threads. */
export async function bfiVectors({ bfi, threads, out }, gguf, texts) {
  const [given, made] = [join(out, 'bfi-texts.json'), join(out, 'bfi-vectors.jsonl')];
  writeFileSync(given, JSON.stringify(texts));
  const r = await spawnCapture(bfi, [gguf, given, made], { ...process.env, BFI_THREADS: String(threads) }, BFI_LIMIT_MS);
  if (r.code !== 0) throw new Error(`embed_texts exited ${r.code}: ${r.err.trim().slice(-400)}`);
  const rows = readFileSync(made, 'utf8').trim().split('\n').map((line) => JSON.parse(line));
  if (rows.length !== texts.length) throw new Error(`embed_texts gave ${rows.length} vectors for ${texts.length} texts`);
  return rows;
}

/** `text` in NFC, its special tokens apart: a mark after one must not join its ">". */
export const composed = (text) => text.split(/(<\|[a-z_]+\|>)/).map((part) => part.normalize('NFC')).join('');

const same = (a, b) => a.length === b.length && a.every((id, i) => id === b[i]);

/**
 * One row per text of `names`, and what is outside LIMITS. `official` holds the ids of the model's
 * own tokenizer, `float` llama.cpp's rows on the float weights.
 */
export function verdict(names, { bfi, llama, float, official }) {
  const failures = [];
  const rows = names.map((name, i) => {
    const [b, l, f] = [bfi[i], llama[i], float[i]];
    const fail = (why) => failures.push(`${name}: ${why}`);
    if (b.ids.length > INPUT_LIMIT || (b.cut_tokens && b.ids.length !== INPUT_LIMIT)) fail(`bfi read ${b.ids.length} tokens and cut ${b.cut_tokens ?? 0}, at a limit of ${INPUT_LIMIT}`);
    if (!same(b.ids, keptOf(official[i], b.cut_tokens))) fail("bfi's token ids are not those of the model's tokenizer");
    if (!same(b.ids, l.ids)) fail("bfi's token ids are not llama.cpp's");
    if (b.ids.at(-1) !== END) fail(`the last token is ${b.ids.at(-1)}, not ${END}`);
    if (!(Math.abs(length(b.vector) - 1) <= LIMITS.length)) fail(`the vector's length is ${length(b.vector)}`);
    const row = { name, tokens: b.ids.length, cosine: cosine(b.vector, l.vector), bfiFloat: 1 - cosine(b.vector, f.vector), llamaFloat: 1 - cosine(l.vector, f.vector), bfiMs: b.ms, llamaMs: l.ms };
    if (!(row.cosine >= LIMITS.cosine)) fail(`cosine ${row.cosine.toFixed(6)} with llama.cpp, at least ${LIMITS.cosine} needed`);
    row.floatRatio = floatRatioOf([row]);
    return row;
  });
  const meanCosine = mean(rows.map((r) => r.cosine));
  if (!(meanCosine >= LIMITS.meanCosine)) failures.push(`mean cosine ${meanCosine.toFixed(6)}, at least ${LIMITS.meanCosine} needed`);
  const floatRatio = floatRatioOf(rows);
  const floatRatioWithoutEmpty = floatRatioOf(rows.filter((r) => r.name !== 'empty'));
  const hold = (value, limit, of) => {
    // null compares as 0, so it is refused by name.
    if (value !== null && value <= limit) return;
    const found = value === null ? 'bfi\'s distance from the float weights over llama.cpp\'s cannot be measured' : `bfi is ${times(value)} times as far from the float weights as llama.cpp`;
    failures.push(`${found}${of}, at most ${limit} allowed`);
  };
  hold(floatRatio, LIMITS.floatRatio, '');
  hold(floatRatioWithoutEmpty, LIMITS.floatRatioWithoutEmpty, ', without the text named empty');
  return { rows, meanCosine, floatRatio, floatRatioWithoutEmpty, failures };
}

export function markdown({ rows, meanCosine, floatRatio, floatRatioWithoutEmpty, failures }, threads, changed = []) {
  const cells = (r) => [r.name, r.tokens, r.cosine.toFixed(6), r.bfiFloat.toExponential(2), r.llamaFloat.toExponential(2), times(r.floatRatio), r.bfiMs.toFixed(0), r.llamaMs.toFixed(0)];
  return [
    `**${failures.length ? 'FAIL' : 'PASS'}**: ${rows.length} texts, ${threads} threads. Cosine of bfi with llama.cpp: least ${Math.min(...rows.map((r) => r.cosine)).toFixed(6)}, mean ${meanCosine.toFixed(6)}. bfi's distance from the float weights is ${times(floatRatio)} times llama.cpp's, and ${times(floatRatioWithoutEmpty)} times without the text named empty.`,
    '',
    `llama.cpp was given the NFC form, another text than bfi's, of: ${changed.join('; ') || 'none'}.`,
    '',
    ...failures.map((f) => `- ${f}`),
    '',
    '| text | tokens | cosine | bfi from float | llama.cpp from float | float ratio | bfi ms | llama.cpp ms |',
    '|---|---|---|---|---|---|---|---|',
    ...rows.map((r) => `| ${cells(r).join(' | ')} |`),
    '',
  ].join('\n');
}

async function run(o) {
  const texts = TEXTS.map((t) => t.text);
  const nfc = texts.map(composed);
  const bfi = await bfiVectors(o, o.gguf, texts);
  const cuts = bfi.map((r) => r.cut_tokens);
  const llama = await llamaVectors(o, o.gguf, nfc, cuts);
  const float = await llamaVectors(o, o.float, nfc, cuts);
  const official = JSON.parse(readFileSync(join(o.out, 'official-ids.json'), 'utf8'));
  const result = verdict(TEXTS.map((t) => t.name), { bfi, llama, float, official });
  const text = markdown(result, o.threads, TEXTS.filter((t, i) => t.text !== nfc[i]).map((t) => t.name));
  writeFileSync(join(o.out, 'results.md'), text);
  writeFileSync(join(o.out, 'results.json'), JSON.stringify({ limits: LIMITS, ...result }));
  console.log(text);
  if (result.failures.length) process.exitCode = 1;
}

if (process.argv[1]?.endsWith('embed-parity.mjs')) {
  const text = { type: 'string' };
  const { values, positionals } = parseArgs({ allowPositionals: true, options: { server: text, bfi: text, gguf: text, float: text, threads: text, out: text } });
  mkdirSync(values.out, { recursive: true });
  if (positionals[0] === 'texts') writeFileSync(join(values.out, 'texts.json'), JSON.stringify(TEXTS.map((t) => t.text)));
  else await run(values);
}
