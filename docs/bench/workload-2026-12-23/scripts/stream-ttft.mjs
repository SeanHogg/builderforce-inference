// Time to the first streamed text frame vs the whole response, per API dialect.
// node stream-ttft.mjs <port>
const port = process.argv[2] ?? "11555";
const base = `http://127.0.0.1:${port}`;
const q = "Write a haiku about rust compilers. /no_think";
const reqs = [
  ["/v1/chat/completions", { model: process.argv[3] ?? "", messages: [{ role: "user", content: q }], max_tokens: 48, temperature: 0, stream: true }],
  ["/v1/completions", { model: process.argv[3] ?? "", prompt: "Once upon a time", max_tokens: 48, temperature: 0, stream: true }],
  ["/v1/messages", { model: process.argv[3] ?? "", messages: [{ role: "user", content: q }], max_tokens: 48, temperature: 0, stream: true }],
  ["/api/chat", { model: process.argv[3] ?? "", messages: [{ role: "user", content: q }], options: { num_predict: 48, temperature: 0 }, stream: true }],
  ["/api/generate", { model: process.argv[3] ?? "", prompt: "Once upon a time", options: { num_predict: 48, temperature: 0 }, stream: true }],
];
for (const [path, body] of reqs) {
  const t0 = performance.now();
  const res = await fetch(base + path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const reader = res.body.getReader();
  let first = null, chunks = 0, bytes = 0, text = "";
  const dec = new TextDecoder();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const s = dec.decode(value);
    if (first === null && /"(content|text|response)":"[^"]/.test(s)) first = performance.now() - t0;
    chunks++; bytes += value.length; text += s;
  }
  const total = performance.now() - t0;
  console.log(`${path}: status ${res.status}, first text ${first?.toFixed(0)} ms, total ${total.toFixed(0)} ms, ${chunks} body chunks, ${bytes} bytes`);
}
