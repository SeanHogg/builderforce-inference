// Whether bfi-node and bfi-web embed a text as bfi_runtime::Engine does (embed-parity.yml): the
// product embeds through them, and bench/embed-parity.mjs compares only the Engine with llama.cpp.
//
//   embed-hosts.mjs --addon FILE.node --gguf FILE --out DIR     after embed-parity.mjs run
//
// The limits, fixed before the first run: as many tokens as the Engine reads, and a cosine of at
// least 0.9999 with its vector. The hosts cut an input at 1,024 tokens. There the count must be
// 1,024 and the two hosts are held to each other; how far the cut moves a vector is only reported.
// A host reports how many tokens it read, not which; a wrong id would show in the vector.
import assert from 'node:assert/strict';
import { createReadStream, readFileSync, statSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { basename, dirname, join, resolve } from 'node:path';
import { Readable } from 'node:stream';
import { parseArgs } from 'node:util';

import { inChrome, inCrate } from '../crates/bfi-web/in-chrome.mjs';
import { TEXTS } from './embed-parity-texts.mjs';
import { cosine } from './embed-parity.mjs';

export const LIMITS = { cosine: 0.9999, tokens: 1024 };
const RECIPE = { model: 'qwen3-embedding-0.6b', revision: 'r3' };
const CHROME_LIMIT_MS = 90 * 60_000;

/** One row per text, and what is outside LIMITS. `engine`: embed_texts' rows; `hosts`: `{ name: responses }`. */
export function compare(names, engine, hosts) {
  const failures = [];
  const vector = (host, i) => hosts[host][i].data[0].embedding;
  const [first] = Object.keys(hosts);
  const rows = names.flatMap((name, i) => Object.keys(hosts).map((host) => {
    const [full, tokens] = [engine[i].ids.length, hosts[host][i].usage.prompt_tokens];
    const cut = full > LIMITS.tokens;
    const row = { name, host, full, tokens, cosine: cosine(vector(host, i), engine[i].vector), toFirst: cosine(vector(host, i), vector(first, i)) };
    if (tokens !== Math.min(full, LIMITS.tokens)) failures.push(`${name}, ${host}: ${tokens} tokens read of ${full}`);
    if (!((cut ? row.toFirst : row.cosine) >= LIMITS.cosine)) failures.push(`${name}, ${host}: cosine ${(cut ? row.toFirst : row.cosine).toFixed(6)} with ${cut ? first : 'the Engine'}`);
    if (hosts[host][i].bfi.revision !== RECIPE.revision) failures.push(`${name}, ${host}: revision ${hosts[host][i].bfi.revision}`);
    return row;
  }));
  return { rows, failures };
}

export const markdown = ({ rows, failures }) => [
  `**${failures.length ? 'FAIL' : 'PASS'}**: bfi-node and bfi-web against bfi_runtime::Engine. Least cosine where nothing is cut: ${Math.min(...rows.filter((r) => r.full <= LIMITS.tokens).map((r) => r.cosine)).toFixed(6)}.`,
  '',
  ...failures.map((f) => `- ${f}`),
  '',
  '| text | host | tokens | read | cosine with the Engine | with bfi-node |',
  '|---|---|---|---|---|---|',
  ...rows.map((r) => `| ${r.name} | ${r.host} | ${r.full} | ${r.tokens} | ${r.cosine.toFixed(6)} | ${r.toFirst.toFixed(6)} |`),
  '',
].join('\n');

async function inNode(addon, gguf, texts) {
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

if (process.argv[1]?.endsWith('embed-hosts.mjs')) {
  const text = { type: 'string' };
  const { values: o } = parseArgs({ options: { addon: text, gguf: text, out: text } });
  const engine = readFileSync(join(o.out, 'bfi-vectors.jsonl'), 'utf8').trim().split('\n').map((line) => JSON.parse(line));
  // embed() refuses an empty text.
  const used = TEXTS.map((t, i) => ({ ...t, i })).filter((t) => t.text !== '');
  const texts = used.map((t) => t.text);
  const node = await inNode(o.addon, o.gguf, texts);
  const web = await inChrome({ pages: { '/': page(o.gguf, texts) }, dirs: { '/pkg/': inCrate('pkg'), '/model/': dirname(resolve(o.gguf)) }, timeoutMs: CHROME_LIMIT_MS });
  assert.equal(web.error, undefined);
  for (const { support } of [node, web]) assert.equal(support.embeddingModels[RECIPE.model].revision, RECIPE.revision);
  const parsed = (r) => r.responses.map((json) => JSON.parse(json));
  const result = compare(used.map((t) => t.name), used.map((t) => engine[t.i]), { 'bfi-node': parsed(node), 'bfi-web': parsed(web) });
  writeFileSync(join(o.out, 'hosts.md'), markdown(result));
  console.log(markdown(result));
  if (result.failures.length) process.exitCode = 1;
}
