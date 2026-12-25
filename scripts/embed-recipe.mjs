// What a host may rely on in `support().embedding` and every `embed()` response, checked for bfi-node and bfi-web alike:
// it labels stored vectors with `bfi.revision`, so a response without it, or with another
// revision than the engine's source names, would file them under the wrong recipe.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

/** `EMBED_RECIPE_REVISION`, the one place the revision is written. */
export const RECIPE_REVISION = readFileSync(new URL('../crates/bfi-models/src/embed.rs', import.meta.url), 'utf8')
  .match(/EMBED_RECIPE_REVISION: &str = "([^"]+)"/)[1];

/** The inputs both hosts embed: a string, an array of one, an array of several. */
export const INPUTS = ['a', ['b'], ['c', 'd e', 'f']];

/** Check the response JSON to `{ input }` against `support()`, which was asked first. */
export function checkEmbedResponse(support, input, json) {
  const response = JSON.parse(json);
  const { dimensions, ...recipe } = response.bfi;
  assert.deepEqual(support.embedding, recipe, 'support().embedding');
  assert.equal(response.bfi.revision, RECIPE_REVISION, 'bfi.revision');
  assert.equal(response.data.length, [input].flat().length);
  for (const { embedding } of response.data) assert.equal(embedding.length, dimensions);
}
