#!/usr/bin/env node
/**
 * support() and every embed response of `pkg/` in a real browser name the recipe's revision,
 * as the addon's do (crates/bfi-node/test/embed-revision.test.mjs).
 *
 *   npm run build && node embed/run.mjs <toy.gguf>
 *
 * The toy model is what crates/bfi-engine/tests/device_lost.rs writes to target/tmp.
 */
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { basename, dirname, resolve } from 'node:path';

import { checkEmbedResponse, INPUTS } from '../../../scripts/embed-recipe.mjs';
import { inChrome, inCrate } from '../in-chrome.mjs';

const toy = process.argv[2] && resolve(process.argv[2]);
if (!toy || !existsSync(toy) || !existsSync(inCrate('pkg', 'bfi_web.js'))) {
  console.error('usage: node embed/run.mjs <toy.gguf>, after `npm run build`');
  process.exit(2);
}

const PAGE = `<!doctype html><meta charset="utf-8"><script type="module">
const result = { responses: [] };
try {
  const { default: init, BfiEngine } = await import('/pkg/bfi_web.js');
  await init({ module_or_path: '/pkg/bfi_web_bg.wasm' });
  result.support = await BfiEngine.support();
  const engine = await BfiEngine.create({ backend: 'cpu' });
  const file = await fetch('/model/${basename(toy)}');
  await engine.load(file.body, Number(file.headers.get('content-length')));
  for (const input of ${JSON.stringify(INPUTS)}) result.responses.push(await engine.embed(JSON.stringify({ input })));
} catch (e) {
  result.error = String(e?.stack ?? e);
}
await fetch('/result', { method: 'POST', body: JSON.stringify(result) });
</script>`;

const { error, support, responses } = await inChrome({
  pages: { '/': PAGE },
  dirs: { '/pkg/': inCrate('pkg'), '/model/': dirname(toy) },
});
assert.equal(error, undefined);
assert.equal(responses.length, INPUTS.length);
INPUTS.forEach((input, i) => checkEmbedResponse('bfi-web', support, input, responses[i]));
console.log(`embed ok: ${responses.length} responses report the revision support() names`);
