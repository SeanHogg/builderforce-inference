// What a host may rely on in `support().embedding` and every `embed()` response, checked for
// bfi-node and bfi-web alike:
// it labels stored vectors with `bfi.revision`, so a response without it, or with another
// revision than the engine's source names, would file them under the wrong recipe.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const engine = readFileSync(new URL('../crates/bfi-engine/src/embed.rs', import.meta.url), 'utf8');
/** The longest input embed() reads, in tokens. */
const MAX_INPUT_TOKENS = Number(engine.match(/const MAX_INPUT_TOKENS: usize = (\d+);/)[1]);
const source = readFileSync(new URL('../crates/bfi-models/src/embed.rs', import.meta.url), 'utf8');
const constant = (name) => JSON.parse(source.match(new RegExp(`const ${name}: [^=]+ = ([^;]+);`))[1]);

/** The recipe as the engine's source writes it, the one place it is written. */
export const RECIPE = {
  revision: constant('EMBED_RECIPE_REVISION'),
  pooling: constant('EMBED_POOLING'),
  normalised: constant('EMBED_NORMALISED'),
};

/** The model with a revision for each host: its vectors from the two must not share an index. Every
 *  other model, Bonsai among them, has RECIPE on both, which does not establish browser/native
 *  parity: keep separate indexes by host and revision. Written out here, so that a host that
 *  advertises the other's revision fails. */
export const QWEN = { model: 'qwen3-embedding-0.6b', revisions: { 'bfi-node': 'r3', 'bfi-web': 'r3-web' } };

/** Check what `support()` of `host` says of the models with a recipe of their own. */
export function checkEmbeddingModels(host, support) {
  assert.deepEqual(support.embeddingModels, { [QWEN.model]: { ...RECIPE, revision: QWEN.revisions[host] } }, `${host}: support().embeddingModels`);
}

/** The inputs both hosts embed: a string, an array of one, an array of several, one of them longer
 *  than embed() reads. The toy model has a token per byte and no end token. */
export const INPUTS = ['a', ['b'], ['c', 'd e', 'f'], ['g', 'h'.repeat(MAX_INPUT_TOKENS + 476), 'i'.repeat(MAX_INPUT_TOKENS)]];

/** Check the response JSON to `{ input }` against `support()` of `host`, which was asked first. */
export function checkEmbedResponse(host, support, input, json) {
  checkEmbeddingModels(host, support);
  const response = JSON.parse(json);
  const { dimensions, ...recipe } = response.bfi;
  assert.deepEqual(support.embedding, RECIPE, 'support().embedding');
  assert.deepEqual(recipe, RECIPE, 'bfi');
  assert.equal(response.data.length, [input].flat().length);
  for (const { embedding } of response.data) assert.equal(embedding.length, dimensions);
  // regression: a text was cut and nothing in the response said so.
  const cut = [input].flat().map((text) => (text.length > MAX_INPUT_TOKENS ? text.length - MAX_INPUT_TOKENS : undefined));
  assert.deepEqual(response.data.map((d) => d.cut_tokens), cut, 'cut_tokens');
  const read = [input].flat().reduce((sum, text) => sum + Math.min(text.length, MAX_INPUT_TOKENS), 0);
  assert.deepEqual(response.usage, { prompt_tokens: read, total_tokens: read }, 'usage');
}
