// What a host may rely on in `support().embedding` and every `embed()` response, checked for
// bfi-node and bfi-web alike:
// it labels stored vectors with `bfi.revision`, so a response without it, or with another
// revision than the engine's source names, would file them under the wrong recipe.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const source = readFileSync(new URL('../crates/bfi-models/src/embed.rs', import.meta.url), 'utf8');
const constant = (name) => JSON.parse(source.match(new RegExp(`const ${name}: [^=]+ = ([^;]+);`))[1]);

/** The recipe as the engine's source writes it, the one place it is written. */
export const RECIPE = {
  revision: constant('EMBED_RECIPE_REVISION'),
  pooling: constant('EMBED_POOLING'),
  normalised: constant('EMBED_NORMALISED'),
};

/** The inputs both hosts embed: a string, an array of one, an array of several. */
export const INPUTS = ['a', ['b'], ['c', 'd e', 'f']];

/** Check the response JSON to `{ input }` against `support()`, which was asked first. */
export function checkEmbedResponse(support, input, json) {
  const response = JSON.parse(json);
  const { dimensions, ...recipe } = response.bfi;
  assert.deepEqual(support.embedding, RECIPE, 'support().embedding');
  assert.deepEqual(recipe, RECIPE, 'bfi');
  assert.equal(response.data.length, [input].flat().length);
  for (const { embedding } of response.data) assert.equal(embedding.length, dimensions);
}
