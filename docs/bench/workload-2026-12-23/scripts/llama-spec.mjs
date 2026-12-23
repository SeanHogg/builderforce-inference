// Decode tok/s on the same three chat prompts `bfi bench --draft-model` uses (bench.rs
// ordinary_prompts). Each prompt is primed (cached), then generated greedily.
// usage: node llama-spec.mjs <url> <n_predict> <label>
const [url, nPredict, label] = process.argv.slice(2);
const qs = [
  'Write a Rust function that parses a semantic version string like 1.2.3 into a struct.',
  'Explain the difference between a mutex and a read-write lock, with a short example.',
  'Write a Python function that merges two sorted lists into one sorted list.',
];
const prompts = qs.map(q => `<|im_start|>user\n${q} /no_think<|im_end|>\n<|im_start|>assistant\n`);

async function complete(prompt, n) {
  const res = await fetch(`${url}/completion`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ prompt, n_predict: n, temperature: 0, top_k: 1, cache_prompt: true, id_slot: 0 }),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  return res.json();
}

let n = 0, ms = 0, drafted = 0, accepted = 0;
for (const p of prompts) {
  await complete(p, 1);
  const r = await complete(p, Number(nPredict));
  const t = r.timings ?? {};
  // Same metric as bfi: tokens after the first, over the time after the first.
  n += t.predicted_n; ms += t.predicted_ms;
  drafted += t.draft_n ?? 0; accepted += t.draft_n_accepted ?? 0;
  console.log(JSON.stringify({ engine: label, predicted_n: t.predicted_n, predicted_ms: t.predicted_ms,
    tps: t.predicted_per_second, draft_n: t.draft_n, draft_accepted: t.draft_n_accepted, text: r.content.slice(0, 60) }));
}
console.log(JSON.stringify({ engine: label, summary: true, tps: (n / ms) * 1000, drafted, accepted }));
