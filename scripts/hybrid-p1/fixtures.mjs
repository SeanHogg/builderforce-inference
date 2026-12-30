// Read-only, public Apache-2.0 GGUFs. A model file is never a workflow artifact.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { fetchModel, MODELS } from '../../bench/models.mjs';

const pinned = (name, bytes, digest) => {
  const model = MODELS.find(m => m.name === name);
  assert.equal(model.sha256, digest);
  assert.match(model.rev, /^[0-9a-f]{40}$/);
  assert(!model.blocks);
  return { ...model, bytes };
};
export const controls = [
  pinned('qwen35', 811843840, '0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c'),
  pinned('llama', 144811360, '5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83'),
];
// Independent native Mamba parity fixture. No claim that Qwen's hybrid exercises this path.
export const mamba = {
  name: 'mamba', repo: 'mradermacher/Mamba-130M-GGUF', file: 'Mamba-130M.f16.gguf',
  rev: '499448714df0a20b054780e9f3f86766810a7df7', bytes: 261787296,
  sha256: '796c4b341055dc9cd9efd8ead79721be26dd288f82ef92c71bba2f145158b602',
};
export const sha = text => createHash('sha256').update(text).digest('hex');
export const contexts = ['short', '2k'];
export function turns(context) {
  assert(contexts.includes(context));
  const note = context === '2k' ? 'Here is the archive.' + ' blue'.repeat(1984) + '\n' : '';
  const question = [{ role: 'user', content: note + 'Write the first twelve months of the year in English. Begin with January.' }];
  // A fixed, public assistant message keeps the follow-up independent of generated outputs.
  const follow = [...question, { role: 'assistant', content: 'January, February, March.' },
    { role: 'user', content: 'Continue the list of months starting with April.' }];
  const make = messages => JSON.stringify({ stream: true, max_tokens: 32, temperature: 0, messages });
  return { initial: make(question), replay: make(question), follow: make(follow) };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  mkdirSync('models', { recursive: true });
  for (const model of process.env.CANDIDATE ? [...controls, mamba] : controls) {
    const path = await fetchModel(model, resolve('models'));
    assert.equal(statSync(path).size, model.bytes);
    console.log(model.name, model.sha256, model.bytes);
  }
}
