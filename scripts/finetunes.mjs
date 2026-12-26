// One published fine-tune per family of LORA_ARCHITECTURES (crates/bfi-models/src/lora/names.rs),
// its training merged into the weights by its author, for bench/arch-parity.mjs to compare with
// llama.cpp (.github/workflows/lora-check.yml).
//
// Run: node scripts/finetunes.mjs <dir>
// Prints `name=path` per model once its file in <dir> has the pinned hash.
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';

import { fetchModel } from '../bench/models.mjs';

const FINETUNES = [
  { name: 'qwen3-finetune', repo: 'irtiqa-research/PromptMate-GGUF', rev: 'ac74e5024eb87e1ff50eeb8591541be37657e606', file: 'promptmate-q8_0.gguf', sha256: 'abeca03939e102028298c1fb298d1d75f0f7927184fac12fd6b3c958444596be' },
  { name: 'llama-finetune', repo: 'prithivMLmods/SmolLM2-Rethink-135M-GGUF', rev: '7b7385a453ddc00b2f5e0e1d79140d169b914a05', file: 'SmolLM2-Rethink-135M.Q8_0.gguf', sha256: 'f570221fd7e7a2b4dc48d64c8f8165b3d59674caac7c0f314ea9cb70dc21b29a' },
  { name: 'gemma3-finetune', repo: 'RamanaS25/polish-gemma-270m-gguf', rev: 'd93441292034ffea3cb1a6e690b2b5264f25ce1b', file: 'polish-gemma-270m-Q8_0.gguf', sha256: 'df3d050da2b9bad9434dc842f356af981f520f29735f00b51aefb08d257ddc26' },
  { name: 'phi3-finetune', repo: 'RichardErkhov/xw17_-_Phi-3-mini-4k-instruct_finetuned_s01-gguf', rev: '68567e4bac2dfa8b7fe4a637d48257e30b316c09', file: 'Phi-3-mini-4k-instruct_finetuned_s01.Q4_0.gguf', sha256: 'c633184faee90e494fade83fbda7d25c77249a78cc6b28e7572fd1a97e0cff0d' },
  { name: 'qwen35-finetune', repo: 'OpenWhispr/openwhispr-text-edit-0.8b-GGUF', rev: '10d3c105d746f24f3ea7e18b151fef77ef62a39b', file: 'openwhispr-text-edit-0.8b-v1-Q8_0.gguf', sha256: '679ae96080489d6f97fd50222d59f9b25a7401973325ae383e700e127ecf989b' },
];

const [dir] = process.argv.slice(2);
if (!dir) throw new Error('usage: node scripts/finetunes.mjs <dir>');
mkdirSync(dir, { recursive: true });
for (const model of FINETUNES) console.log(`${model.name}=${await fetchModel(model, resolve(dir))}`);
