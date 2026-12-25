// What a change of the embeddings does to search: which passages of a fixed corpus are among the
// ten nearest to each query (bench/embed-parity.mjs embeds them).
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const TOP = 10;
const PASSAGES = 200;
const CHUNK = 900;

/** Questions a developer has asked of this code, each with the file that answers it. */
export const QUERIES = [
  ['how are attention keys outside the sliding window masked', 'crates/bfi-core/src/cpu/attention.rs'],
  ['reuse the rotary sin and cos values for every layer of a step', 'crates/bfi-core/src/cpu/rope_angles.rs'],
  ['which GGUF architectures are registered as dense families', 'crates/bfi-models/src/family/registry.rs'],
  ['how much context fits in the KV cache memory budget', 'crates/bfi-models/src/kv_plan.rs'],
  ['merge a LoRA adapter into the base weights', 'crates/bfi-models/src/lora/merge.rs'],
  ['parse the header of a GGUF file from bytes', 'crates/bfi-gguf/src/header.rs'],
  ['top-p and top-k filtering when sampling the next token', 'crates/bfi-runtime/src/sample/filter.rs'],
  ['find tool calls in the text a model generated', 'crates/bfi-runtime/src/tools/parse.rs'],
  ['check the bearer token of an incoming request', 'crates/bfi-server/src/auth.rs'],
  ['quantize a row to one bit per weight', 'crates/bfi-gguf/src/types/q1_0.rs'],
];

/** More of the corpus, so that an answer competes with text about the same project. */
const OTHERS = [
  'README.md',
  'docs/PRD-native-engine.md',
  'docs/PRD-bfi-web.md',
  'docs/bench/cpu-decode-2026-12-23.md',
  'docs/bench/cpu-kernels-phase3-2026-12-23.md',
  ...['cpu/qmatmul', 'cpu/kv', 'team', 'tensor', 'simd/act', 'simd/repack', 'resident/device', 'kernels/gemm'].map((f) => `crates/bfi-core/src/${f}.rs`),
  ...['decoder', 'hadamard', 'session', 'state', 'weights', 'qwen35/delta'].map((f) => `crates/bfi-models/src/${f}.rs`),
  ...['chat', 'openai/turn', 'engine/generate', 'engine/prefill', 'tokenize/bpe', 'store/resolve'].map((f) => `crates/bfi-runtime/src/${f}.rs`),
  ...['streaming', 'handlers/openai', 'discovery'].map((f) => `crates/bfi-server/src/${f}.rs`),
];

/** `text` cut at line ends into chunks of about CHUNK characters. */
export function chunksOf(text) {
  const chunks = [''];
  for (const line of text.replaceAll('\r\n', '\n').split('\n')) {
    if (chunks.at(-1).length + line.length > CHUNK && chunks.at(-1).trim()) chunks.push('');
    chunks[chunks.length - 1] += `${line}\n`;
  }
  return chunks.filter((c) => c.trim().length > 40);
}

/** `count` of `items`, spread evenly. */
const spread = (items, count) => Array.from({ length: Math.min(count, items.length) }, (_, i) => items[Math.floor((i * items.length) / Math.min(count, items.length))]);

/** The passages, `{ file, text }`: every chunk of the answering files, and others up to PASSAGES. */
export function corpus(root) {
  const read = (file) => chunksOf(readFileSync(join(root, file), 'utf8')).map((text) => ({ file, text }));
  const answers = QUERIES.flatMap(([, file]) => read(file));
  return [...answers, ...spread(OTHERS.flatMap(read), PASSAGES - answers.length)];
}

/** The indices of the TOP passages nearest to `query`; every vector has unit length. */
export function nearest(query, passages) {
  const score = passages.map((p) => p.reduce((sum, v, i) => sum + v * query[i], 0));
  return score.map((_, i) => i).sort((a, b) => score[b] - score[a]).slice(0, TOP);
}

/** `runs`: `{ name: vectors }`, the queries' first and then the passages'. A Markdown report. */
export function retrievalReport(passages, runs) {
  const names = Object.keys(runs);
  const tops = names.map((name) => QUERIES.map((_, q) => nearest(runs[name][q], runs[name].slice(QUERIES.length))));
  const pairs = names.flatMap((_, a) => names.slice(a + 1).map((_, i) => [a, a + 1 + i]));
  const shared = ([a, b], q) => tops[a][q].filter((i) => tops[b][q].includes(i)).length;
  const place = (top, q) => top.findIndex((i) => passages[i].file === QUERIES[q][1]) + 1 || '-';
  const mean = (xs) => (xs.reduce((a, b) => a + b, 0) / xs.length).toFixed(1);
  const all = QUERIES.map((_, q) => q);
  return [
    `${passages.length} passages of about ${CHUNK} characters. Shared: passages in both top ${TOP}. Rank: the first passage of the answering file in the top ${TOP}.`,
    '',
    `| query | ${pairs.map(([a, b]) => `shared ${names[a]} / ${names[b]}`).join(' | ')} | ${names.map((n) => `rank ${n}`).join(' | ')} |`,
    `|---|${[...pairs, ...names].map(() => '---').join('|')}|`,
    ...all.map((q) => `| ${QUERIES[q][0]} | ${pairs.map((p) => shared(p, q)).join(' | ')} | ${tops.map((t) => place(t[q], q)).join(' | ')} |`),
    `| mean, and files found | ${pairs.map((p) => mean(all.map((q) => shared(p, q)))).join(' | ')} | ${tops.map((t) => `${all.filter((q) => place(t[q], q) !== '-').length} of ${all.length}`).join(' | ')} |`,
  ].join('\n');
}
