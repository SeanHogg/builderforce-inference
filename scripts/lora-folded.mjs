// A published adapter over Bonsai 2's Hadamard-folded weights, merged by bfi at load, against
// llama.cpp, which adds the adapter's product to each folded matrix's: such weights cannot be
// merged with it before conversion, as scripts/lora-check.py does for the other families.
//
// Run: node scripts/lora-folded.mjs --server <llama-server> --llama-cpp <checkout> --bfi <examples/lora_parity>
//        --threads 4 --dir <work>
// Both engines run the file's first blocks with the weights as f32, so that neither rounds the
// activations to 8 bits.
import { execFileSync } from 'node:child_process';
import { chmodSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';

import { fetchModel, pickModels } from '../bench/models.mjs';
import { llamaRuns } from '../bench/parity-llama.mjs';

/** Three gated-delta layers and a full-attention one. */
const BLOCKS = 4;
const [MODEL] = pickModels(['qwen35-bonsai2-4b']);
// Rank 32 on all twelve projections, trained on MODEL's file.
const ADAPTER = { repo: 'ahtx/AH-Mechanic-1-4B-Kindi', rev: '4a049e227fd94de739e8c44ae55920132f735576' };
const ADAPTER_CONFIG = { ...ADAPTER, file: 'adapter_config.json', sha256: '3e9acf24cebcb81ba7e8050ddde8ac7d53cd7e6071fe12246ca7a2bb6d5a7f6b' };
const ADAPTER_WEIGHTS = { ...ADAPTER, file: 'adapter_model.safetensors', sha256: 'c7259a2f07afbb9b71e5e24e34470d551082bcb7ecc2568dd11bd160ef5190f3' };
// What the adapter's converter reads of the model MODEL was made from.
const BASE_CONFIG = { repo: 'Qwen/Qwen3.5-4B', rev: '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a', file: 'config.json', sha256: 'ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670' };
const PROMPT = { name: 'prose', text: 'The sea is home to many animals. Three of them, and one thing about each:' };
const TOKENS = 32;

/** The safetensors file `bytes` with the tensors `keep` names only. */
function cutSafetensors(bytes, keep) {
  const start = 8 + Number(bytes.readBigUInt64LE());
  const { __metadata__, ...tensors } = JSON.parse(bytes.toString('utf8', 8, start));
  const header = { __metadata__ };
  const data = [];
  let at = 0;
  for (const [name, t] of Object.entries(tensors).filter(([name]) => keep(name))) {
    const values = bytes.subarray(start + t.data_offsets[0], start + t.data_offsets[1]);
    header[name] = { ...t, data_offsets: [at, (at += values.length)] };
    data.push(values);
  }
  const json = Buffer.from(JSON.stringify(header));
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(json.length));
  return Buffer.concat([length, json, ...data]);
}

const text = { type: 'string' };
const { values: args } = parseArgs({ options: { server: text, 'llama-cpp': text, bfi: text, threads: text, dir: text } });
const run = (exe, ...argv) => execFileSync(exe, argv, { stdio: 'inherit' });
/** The folder `name` of the work directory, made. */
const folder = (name) => {
  const path = resolve(args.dir, name);
  mkdirSync(path, { recursive: true });
  return path;
};

const cut = await fetchModel({ ...MODEL, blocks: BLOCKS }, folder('model'));
const base = join(folder('float'), 'base.gguf');
run(join(dirname(args.server), 'llama-quantize'), '--allow-requantize', cut, base, 'F32', args.threads);

const adapter = folder('adapter');
writeFileSync(join(adapter, ADAPTER_CONFIG.file), readFileSync(await fetchModel(ADAPTER_CONFIG, folder('published'))));
const inBlocks = (name) => Number(/\.layers\.(\d+)\./.exec(name)[1]) < BLOCKS;
writeFileSync(join(adapter, ADAPTER_WEIGHTS.file), cutSafetensors(readFileSync(await fetchModel(ADAPTER_WEIGHTS, folder('published'))), inBlocks));
await fetchModel(BASE_CONFIG, folder('config'));
const converted = join(folder('float'), 'adapter.gguf');
run('python', join(args['llama-cpp'], 'convert_lora_to_gguf.py'), '--base', folder('config'), '--outtype', 'f32', '--outfile', converted, adapter);

// llamaRuns starts the server it is given with flags of its own.
const server = join(folder('float'), 'llama-server-adapted.sh');
writeFileSync(server, `#!/bin/sh\nexec "${resolve(args.server)}" "$@" --lora "${converted}" -ctk f32 -ctv f32\n`);
chmodSync(server, 0o755);
const [{ prompt, steps }] = await llamaRuns({ server, threads: args.threads, context: 2048, n: TOKENS }, base, [PROMPT]);

const reference = join(folder('float'), 'reference.txt');
const lines = steps.map(({ top }) => top.map(({ id, logprob }) => `${id}:${logprob}`).join(' '));
writeFileSync(reference, `${[prompt.join(','), ...lines].join('\n')}\n`);
run(resolve(args.bfi), base, adapter, '--reference', reference);
