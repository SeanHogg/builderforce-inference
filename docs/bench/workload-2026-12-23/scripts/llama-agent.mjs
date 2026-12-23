// Replay bfi bench-agent's prompts against a llama-server: TTFT per turn (client side,
// first streamed token) plus the server's own timings.
// usage: node llama-agent.mjs <url> <prompts.json> <reuse|cold> <label>
import { readFileSync } from 'node:fs';

const [url, promptsPath, mode, label] = process.argv.slice(2);
const { gen, prompts } = JSON.parse(readFileSync(promptsPath, 'utf8'));

async function turn(prompt) {
  const t0 = performance.now();
  const res = await fetch(`${url}/completion`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      prompt, n_predict: gen, temperature: 0, top_k: 1, stream: true,
      cache_prompt: mode === 'reuse', id_slot: 0,
    }),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  const dec = new TextDecoder();
  let buf = '', ttft = null, last = null, pieces = 0;
  for await (const chunk of res.body) {
    buf += dec.decode(chunk, { stream: true });
    let i;
    while ((i = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, i).trim();
      buf = buf.slice(i + 1);
      if (!line.startsWith('data:')) continue;
      const msg = JSON.parse(line.slice(5));
      if (ttft === null && (msg.content ?? '') !== '' ) ttft = performance.now() - t0;
      if (msg.content) pieces++;
      if (msg.stop) last = msg;
    }
  }
  const total = performance.now() - t0;
  const t = last?.timings ?? {};
  return {
    ttft_ms: ttft ?? total, total_ms: total, pieces,
    prompt_n: t.prompt_n, cache_n: t.cache_n ?? last?.tokens_cached, prompt_ms: t.prompt_ms,
    predicted_n: t.predicted_n, predicted_ms: t.predicted_ms,
  };
}

for (let k = 0; k < prompts.length; k++) {
  const r = await turn(prompts[k]);
  console.log(JSON.stringify({ engine: label, mode, turn: k + 1, ...r }));
}
