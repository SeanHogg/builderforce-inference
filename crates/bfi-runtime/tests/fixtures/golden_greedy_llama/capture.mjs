// Greedy 48-token ids from a running llama-server (port 18931) for the 20 prompts of
// golden_greedy.rs, one file per prompt, one id per line. Usage: node capture.mjs <out-dir>
import fs from "node:fs";
const out = process.argv[2];
const prompts = [
  "Hello, world.",
  "Explain what a mutex is in one sentence.",
  "fn fib(n: u32) -> u32 {",
  "def greet(name):\n    return f\"hi {name}\"",
  "SELECT count(*) FROM users WHERE active = 1;",
  "你好，请用一句话介绍量子计算。",
  "日本語で自己紹介してください。",
  "한글 테스트: 오늘 날씨는?",
  "Ship it 🚀 then write a haiku.",
  "Emoji soup 😀🎉🔥💯 — continue.",
  "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>",
  "Call search_code for Tokenizer::encode then stop.",
  "The capital of France is",
  "2 + 2 =",
  "Once upon a time in a small village",
  "JSON: {\"ok\": true, \"n\":",
  "Qwen3 system: you are a careful coder.\nUser: fix the off-by-one.",
  "List three prime numbers greater than 50.",
  "Translate to German: the cat sat on the mat.",
  "Write a Rust match on Option<u32>.",
];
fs.mkdirSync(out, { recursive: true });
for (const [i, prompt] of prompts.entries()) {
  const r = await fetch("http://127.0.0.1:18931/completion", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ prompt, n_predict: 48, temperature: 0, top_k: 1, cache_prompt: false, return_tokens: true }),
  });
  const j = await r.json();
  fs.writeFileSync(`${out}/${String(i).padStart(2, "0")}.ids`, j.tokens.join("\n") + "\n");
  console.log(i, j.tokens.length);
}
