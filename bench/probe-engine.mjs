// One chat turn on a `BfiEngine` (bfi-node or bfi-web, one contract), for bench/release-probe.mjs.
// Runs in Node (probe-node.mjs) and in a browser worker (probe-web.mjs), so it imports nothing.

/**
 * Load the GGUF streamed by `chunks` on the CPU backend and answer `prompt`: `{ info, text, end }`,
 * `end` being the finish_reason and the number of tokens.
 */
export async function runEngine(BfiEngine, chunks, bytes, prompt) {
  const engine = await BfiEngine.create({ backend: 'cpu' });
  const info = await engine.load(chunks, bytes, () => {}, {});
  const request = { stream: false, max_tokens: 32, temperature: 0, messages: [{ role: 'user', content: prompt }] };
  const completion = JSON.parse(await engine.chat(JSON.stringify(request), () => {}, new AbortController().signal));
  const { message, finish_reason } = completion.choices[0];
  return { info, text: message.content || message.reasoning_content || '', end: `${finish_reason} after ${completion.usage.completion_tokens} tokens` };
}
