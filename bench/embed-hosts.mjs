// Whether bfi-node and bfi-web embed a text as bfi_runtime::Engine does (embed-parity.yml): the
// product embeds through them, and bench/embed-parity.mjs compares only the Engine with llama.cpp.
//
//   embed-hosts.mjs --addon FILE.node --gguf FILE --out DIR     after embed-parity.mjs run
//
// The limits, fixed before the first run: as many tokens as the Engine reads, and a cosine of at
// least 0.9999 with its vector. The hosts cut an input at 1,024 tokens. There the count must be
// 1,024, the response must say how many were left out, and the two hosts are held to each other;
// how far the cut moves a vector is only reported. What each host's support() and its last answer
// say is printed whole, but for the numbers of the vector: other programs read those fields.
// A host reports how many tokens it read, not which; a wrong id would show in the vector.
//
// Each host has a verdict of its own. bfi-web does NOT meet the cosine limit (run 51892444900: least
// 0.999126, bfi-node 1.000000), so its vectors must not share an index with native ones, and it has
// a revision of its own (scripts/embed-recipe.mjs), which this checks. By the code,
// not measured: it has no integer kernels (bfi-core/src/simd/wasm.rs), and multiplies by the
// activations as they are, where the native engine rounds them to 8 bits. That known miss is a
// warning; anything else, of either host, fails the check.
import assert from 'node:assert/strict';
import { createReadStream, readFileSync, statSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { basename, dirname, join, resolve } from 'node:path';
import { Readable } from 'node:stream';
import { parseArgs } from 'node:util';

import { inChrome, inCrate } from '../crates/bfi-web/in-chrome.mjs';
import { checkEmbeddingModels, QWEN } from '../scripts/embed-recipe.mjs';
import { TEXTS } from './embed-parity-texts.mjs';
import { cosine } from './embed-parity.mjs';

export const LIMITS = { cosine: 0.9999, tokens: 1024 };
const CHROME_LIMIT_MS = 90 * 60_000;

/** One row per text, and what is outside LIMITS: `failures`, and `webVectors` for the vectors of bfi-web. `engine`: embed_texts' rows; `hosts`: `{ name: responses }`. */
export function compare(names, engine, hosts) {
  const [failures, webVectors] = [[], []];
  const vector = (host, i) => hosts[host][i].data[0].embedding;
  const [first] = Object.keys(hosts);
  const rows = names.flatMap((name, i) => Object.keys(hosts).map((host) => {
    const [full, tokens] = [engine[i].ids.length, hosts[host][i].usage.prompt_tokens];
    const cut = full > LIMITS.tokens;
    const row = { name, host, full, tokens, cosine: cosine(vector(host, i), engine[i].vector), toFirst: cosine(vector(host, i), vector(first, i)) };
    if (tokens !== Math.min(full, LIMITS.tokens)) failures.push(`${name}, ${host}: ${tokens} tokens read of ${full}`);
    const said = hosts[host][i].data[0].cut_tokens;
    if (said !== (cut ? full - LIMITS.tokens : undefined)) failures.push(`${name}, ${host}: cut_tokens ${said} for ${full} tokens`);
    if (!((cut ? row.toFirst : row.cosine) >= LIMITS.cosine)) (host === 'bfi-web' ? webVectors : failures).push(`${name}, ${host}: cosine ${(cut ? row.toFirst : row.cosine).toFixed(6)} with ${cut ? first : 'the Engine'}`);
    if (hosts[host][i].bfi.revision !== QWEN.revisions[host]) failures.push(`${name}, ${host}: revision ${hosts[host][i].bfi.revision}`);
    return row;
  }));
  return { rows, failures, webVectors };
}

const least = (rows, host) => Math.min(...rows.filter((r) => r.host === host && r.full <= LIMITS.tokens).map((r) => r.cosine)).toFixed(6);

export const markdown = ({ rows, failures, webVectors }) => [
  `**${failures.length ? 'FAIL' : 'PASS'}**: bfi-node's tokens, cuts, revision and vectors, and bfi-web's tokens, cuts and revision, against bfi_runtime::Engine. bfi-node's least cosine where nothing is cut: ${least(rows, 'bfi-node')}.`,
  '',
  `**${webVectors.length ? 'NOT MET' : 'MET'}**: bfi-web's vectors within ${LIMITS.cosine} of the Engine's. Least cosine where nothing is cut: ${least(rows, 'bfi-web')}.`,
  '',
  ...[...failures, ...webVectors].map((f) => `- ${f}`),
  '',
  '| text | host | tokens | read | cosine with the Engine | with bfi-node |',
  '|---|---|---|---|---|---|',
  ...rows.map((r) => `| ${r.name} | ${r.host} | ${r.full} | ${r.tokens} | ${r.cosine.toFixed(6)} | ${r.toFirst.toFixed(6)} |`),
  '',
].join('\n');

export async function inNode(addon, gguf, texts) {
  const { BfiEngine } = createRequire(import.meta.url)('../crates/bfi-node/index.js').loadBfiNode(resolve(addon));
  const support = await BfiEngine.support();
  const engine = await BfiEngine.create({ backend: 'cpu' });
  await engine.load(Readable.toWeb(createReadStream(gguf)), statSync(gguf).size);
  const responses = [];
  for (const input of texts) responses.push(await engine.embed(JSON.stringify({ input })));
  engine.dispose();
  return { support, responses };
}

/** The page POSTs one result, so what it has when a text fails comes with the error. */
const page = (gguf, texts) => `<!doctype html><meta charset="utf-8"><script type="module">
const result = { responses: [] };
try {
  const { default: init, BfiEngine } = await import('/pkg/bfi_web.js');
  await init({ module_or_path: '/pkg/bfi_web_bg.wasm' });
  result.support = await BfiEngine.support();
  const engine = await BfiEngine.create({ backend: 'cpu' });
  const file = await fetch('/model/${basename(gguf)}');
  await engine.load(file.body, Number(file.headers.get('content-length')));
  for (const input of ${JSON.stringify(texts).replaceAll('<', '\\u003c')}) result.responses.push(await engine.embed(JSON.stringify({ input })));
} catch (e) {
  result.error = String(e?.stack ?? e);
}
await fetch('/result', { method: 'POST', body: JSON.stringify(result) });
</script>`;

export async function inWeb(gguf, texts) {
  const dirs = { '/pkg/': inCrate('pkg'), '/model/': dirname(resolve(gguf)) };
  const web = await inChrome({ pages: { '/': page(gguf, texts) }, dirs, timeoutMs: CHROME_LIMIT_MS });
  assert.equal(web.error, undefined);
  return web;
}

/** A host's support() and one answer as they are, the vector replaced by its length. */
export const contract = (name, { support, responses }) => {
  const answer = JSON.parse(responses.at(-1));
  for (const entry of answer.data) entry.embedding = `${entry.embedding.length} numbers`;
  return `${name} support(): ${JSON.stringify(support, null, 2)}\n${name} embed(): ${JSON.stringify(answer, null, 2)}`;
};

if (process.argv[1]?.endsWith('embed-hosts.mjs')) {
  const text = { type: 'string' };
  const { values: o } = parseArgs({ options: { addon: text, gguf: text, out: text } });
  const engine = readFileSync(join(o.out, 'bfi-vectors.jsonl'), 'utf8').trim().split('\n').map((line) => JSON.parse(line));
  // embed() refuses an empty text.
  const used = TEXTS.map((t, i) => ({ ...t, i })).filter((t) => t.text !== '');
  const texts = used.map((t) => t.text);
  const node = await inNode(o.addon, o.gguf, texts);
  const web = await inWeb(o.gguf, texts);
  console.log(contract('bfi-node', node), contract('bfi-web', web));
  checkEmbeddingModels('bfi-node', node.support);
  checkEmbeddingModels('bfi-web', web.support);
  const parsed = (r) => r.responses.map((json) => JSON.parse(json));
  const result = compare(used.map((t) => t.name), used.map((t) => engine[t.i]), { 'bfi-node': parsed(node), 'bfi-web': parsed(web) });
  writeFileSync(join(o.out, 'hosts.md'), markdown(result));
  console.log(markdown(result));
  if (result.webVectors.length) console.log(`::warning::bfi-web's vectors do not meet the limit on ${result.webVectors.length} texts`);
  if (result.failures.length) process.exitCode = 1;
}
