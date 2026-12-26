// The same texts through bfi and llama.cpp, as bench/embed-retrieval.mjs compares them.
import { bfiVectors, composed, llamaVectors } from './embed-parity.mjs';

/** Both engines' rows. bfi runs first: llama.cpp is given each text in NFC, without the tokens
 *  that bfi cut from it. */
export async function bothEngines(o, gguf, texts, engines = { bfi: bfiVectors, llama: llamaVectors }) {
  const bfi = await engines.bfi(o, gguf, texts);
  const llama = await engines.llama(o, gguf, texts.map(composed), bfi.map((r) => r.cut_tokens));
  return { 'llama.cpp': llama, bfi };
}
