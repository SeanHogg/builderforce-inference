// Measurement only: how many tokens the thinking models need for a short answer.
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { postJson } from '../bench/local-server.mjs';
import { fetchModel, pickModels } from '../bench/models.mjs';
const PROMPTS = [
  'What is the capital of France? Answer with one word.',
  'Say hi.',
  'Hi',
  '2+2=',
  'Answer at once, without thinking: what is the capital of France?',
  'What is the capital of France? Answer with one word. /no_think',
];
for (const model of pickModels(process.argv.slice(2))) {
  const dir = resolve('models', model.name);
  mkdirSync(dir, { recursive: true });
  const file = await fetchModel(model, dir);
  const b = readFileSync(file).subarray(0, 40_000_000);
  const k = Buffer.from('tokenizer.chat_template');
  const i = b.indexOf(k) + k.length;
  const n = Number(b.readBigUInt64LE(i + 4));
  console.log(`== ${model.name}\n${b.subarray(i + 12, i + 12 + n).toString().slice(-900)}\n--`);
  const server = spawn('target/release/bfi', ['serve', '--port', '18434', '--models-dir', dirname(file)], { stdio: 'inherit' });
  let models;
  while (!models) models = await fetch('http://127.0.0.1:18434/v1/models').then((r) => r.json(), () => new Promise((s) => setTimeout(s, 500)));
  for (const content of PROMPTS) {
    const t = Date.now();
    const r = await postJson(18434, '/v1/chat/completions', { model: models.data[0].id, stream: false, max_tokens: 700, temperature: 0, messages: [{ role: 'user', content }] });
    console.log(`ASKED ${JSON.stringify(content)} ${r.usage.completion_tokens} tokens ${((Date.now() - t) / 1000).toFixed(0)} s: ${JSON.stringify(r.choices[0].message).slice(-260)}`);
  }
  server.kill();
  await new Promise((s) => server.once('close', s));
}
