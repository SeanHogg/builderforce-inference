// The public GGUFs that CI runs bfi on, and their download (.github/workflows/arch-parity.yml and
// release-probe.yml). Each is pinned by Hugging Face revision and SHA256.
//
// Run: node bench/models.mjs <dir> <name>...
// Prints `name=path` per model once its file in <dir> has the pinned hash.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createReadStream, existsSync, mkdirSync, rmSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pipeline } from 'node:stream/promises';

import { cutGguf, cutRead } from './gguf-head.mjs';
import { publishedFile } from './http-range.mjs';

// The Bonsai files are in block types that bfi and llama.cpp b13628 both read: that release has
// no PQ2_0, bfi no Q2_0. With `blocks` a model is cut to that many of its first blocks
// (gguf-head.mjs): its result is about those, never about the whole model. With `ranges` too, the
// file is too large for a CI runner and only the bytes of the cut are downloaded (http-range.mjs):
// `sha256` is then what Hugging Face says the whole file has, and `cutSha256` the cut's own.
// `says` are keys written into the cut: what engines tell by the whole model's number of blocks.
// `llamaArgs` are flags that llama-server needs to run the model at all, in every configuration.
export const MODELS = [
  { name: 'qwen3', repo: 'unsloth/Qwen3-0.6B-GGUF', rev: '50968a4468ef4233ed78cd7c3de230dd1d61a56b', file: 'Qwen3-0.6B-Q8_0.gguf', sha256: 'e150ed544dfe6016930c026a93913a5e3184181ebfe6ab2223ae01dd0491784c' },
  { name: 'llama', repo: 'bartowski/SmolLM2-135M-Instruct-GGUF', rev: '09816acd5d99df7be770d85ea30822623dab342c', file: 'SmolLM2-135M-Instruct-Q8_0.gguf', sha256: '5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83' },
  { name: 'llama-spm', repo: 'TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF', rev: '52e7645ba7c309695bec7ac98f4f005b139cf465', file: 'tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf', sha256: '9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0' },
  { name: 'llama-mistral', repo: 'afrideva/TinyMistral-248M-GGUF', rev: '0f29010c4bb4fb72d9df79e7b3212b3987cbd84d', file: 'tinymistral-248m.q8_0.gguf', sha256: 'dc363a8e84cd930b4ab25265ae147a2b9724381fc51d055fa05366565275ebd0' },
  { name: 'gemma3', repo: 'ggml-org/gemma-3-270m-it-GGUF', rev: 'e7647be17ae1108f2f605ed061ca0608b171afff', file: 'gemma-3-270m-it-Q8_0.gguf', sha256: '0ef57d2c838458a1952664260dcba38e5bdda37494f3af732f06e4add24068e3' },
  { name: 'phi3', repo: 'microsoft/Phi-3-mini-4k-instruct-gguf', rev: 'a64113399c2f6b8ad3e11c394733a2ddadaa7f33', file: 'Phi-3-mini-4k-instruct-q4.gguf', sha256: '8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef' },
  { name: 'qwen35', repo: 'unsloth/Qwen3.5-0.8B-GGUF', rev: '6ab461498e2023f6e3c1baea90a8f0fe38ab64d0', file: 'Qwen3.5-0.8B-Q8_0.gguf', sha256: '0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c' },
  // bf-context's embedder (embed-parity.yml): what it runs, and the same weights as floats
  { name: 'qwen3-embedding', repo: 'Qwen/Qwen3-Embedding-0.6B-GGUF', rev: '370f27d7550e0def9b39c1f16d3fbaa13aa67728', file: 'Qwen3-Embedding-0.6B-Q8_0.gguf', sha256: '06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439' },
  { name: 'qwen3-embedding-f16', repo: 'Qwen/Qwen3-Embedding-0.6B-GGUF', rev: '370f27d7550e0def9b39c1f16d3fbaa13aa67728', file: 'Qwen3-Embedding-0.6B-f16.gguf', sha256: '421a27e58d165478cc7acb984a688c2aa41404968b0203e7cd743ece44c54340' },
  // the only file here with rope scaling: qwen3.rope.scaling.type yarn, factor 4, original context 8192
  { name: 'qwen3-bonsai-1.7b', repo: 'prism-ml/Bonsai-1.7B-gguf', rev: '210a9e99f79cb184909d49595906526eb2b3dd9a', file: 'Bonsai-1.7B-Q1_0.gguf', sha256: '3d7c6c90dd98717a203adb22d5eacd2581850e40aa5327e144b97766cae5f7e3' },
  // Hadamard-folded weights (prism.hadamard.*), the output tied to the embedding
  { name: 'qwen35-bonsai2-2b', repo: 'prism-ml/Ternary-Bonsai-2-2B-gguf', rev: 'a6032a5089ac27e96be3a80c7b42d1ad0bd89887', file: 'Ternary-Bonsai-2-2B-PTQ1_0.gguf', sha256: '36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa' },
  // the same with grouped V heads in the delta-net layers (gdn_v_grouped)
  { name: 'qwen35-bonsai2-4b', repo: 'prism-ml/Ternary-Bonsai-2-4B-gguf', rev: '50ebba61be85e5be07e8083db468ace0fc1bac43', file: 'Ternary-Bonsai-2-4B-PTQ1_0.gguf', sha256: '56711263ec9a9ffeaa74a3a0e58dece8127cf9268404746c721113ca76994d60' },
  // Hadamard metadata of version 1 (one block of 4096, grouped) and an output of its own. The float
  // reference of all 32 blocks is 18 GB; every 4th block has full attention, so 8 hold two.
  { name: 'qwen35-bonsai2-9b-first8', repo: 'prism-ml/Ternary-Bonsai-2-9B-gguf', rev: '82265ccc78ddaac4700286a35e9badcc32376dd9', file: 'Ternary-Bonsai-2-9B-PTQ1_0.gguf', sha256: '3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b', blocks: 8 },
  // Mixture of experts, whole: 28 layers of 4 experts, 2 per token, softmax and normalised.
  // Apache-2.0. As floats 6.2 GB. The smaller qwen3moe files with a licence have Q5_0 tensors, which bfi could not read when this was chosen.
  { name: 'qwen3moe', repo: 'mradermacher/Qwen3-MOE-4x0.6B-2.4B-Writing-Thunder-GGUF', rev: '7bde5ba921ce6969f494d75b6c98b8c211ca4d45', file: 'Qwen3-MOE-4x0.6B-2.4B-Writing-Thunder.Q4_K_M.gguf', sha256: '91148406848e4d4c5a8845d44a94a6c349cc32efbf80440d7935124235ca10c0' },
  // GLM 4.5 Air with half its experts pruned: 64, 8 per token, by sigmoid and bias, and a shared
  // one. MIT. Block 0 is dense, so 3 hold two with experts: 2.8 GB of 37.4, and 7.9 GB as F16.
  // The same blocks of the unpruned model would be 12.3 GB as F16, too near what a runner has.
  { name: 'glm4moe-first3', repo: 'mradermacher/ArliAI_GLM-4.5-Air-Derestricted_REAP50_Creative-GGUF', rev: '6a0fd9c6f50c3d89d3e74cac9143c2e89800e290', file: 'ArliAI_GLM-4.5-Air-Derestricted_REAP50_Creative.Q4_K_M.gguf', sha256: '29dd51b433e98b2d6cdbe0c184790138ff215def6ee9d548150b27d9d3880fd6', cutSha256: '2f261b6541603db7c11ac4970e66b2e2bfbd20688e928bc7086158824c58846e', blocks: 3, ranges: true },
  // Compressed attention (deepseek2), in its two forms. Block 0 of both is dense, so 3 hold two
  // with experts. GLM 4.7 Flash: queries in two steps, 64 experts, 4 per token, scaled by 1.8, and
  // no MTP blocks. MIT. 1.3 GB of 18.5, and 4.0 GB as F16. Its header names no gating: 47 blocks
  // and its vocabulary mean a sigmoid.
  // GLM's runs are without llama.cpp's repacked weights: on a CPU with AMX, b13628 puts attn_k_b and
  // attn_v_b into AMX's buffer when it loads, and then has no kernel to multiply them by permuted
  // tensors: the queries for attn_k_b and, with flash attention, its result for attn_v_b. It aborts
  // ("GGML_ASSERT(*cur_backend_id != -1)"). An `-ot` override to the CPU does not help.
  {
    name: 'deepseek2-glm-first3', repo: 'bartowski/zai-org_GLM-4.7-Flash-GGUF', rev: '464d07505b441959737cd04d900f047469614c8d', file: 'zai-org_GLM-4.7-Flash-Q4_K_M.gguf', sha256: '42c0c1a30fe2f30097ffedd554a94c2d6abc5f95b8a35ce99cd523f78ef6711b', cutSha256: '4b5c12bb1c4a5fe46f312b58300cb8e9c5b2fa4defa6e517514981255c6db14a', blocks: 3, ranges: true,
    says: { 'deepseek2.expert_gating_func': 2 }, llamaArgs: ['--no-repack'],
  },
  // DeepSeek V2 Lite: queries by one matrix, softmax, YaRN by 40 with a log multiplier, and the
  // older attn_kv_b, whose values llama.cpp caches uncompressed. DeepSeek's model licence. 1.2 GB of
  // 10.4, and 3.3 GB as F16; its fourth block is the first with a Q5_0 tensor, which no model here has. 27 blocks
  // mean one matrix: with 3, llama.cpp does not load a file without a q_lora_rank, and 0 is none.
  {
    name: 'deepseek2-lite-first3', repo: 'mradermacher/DeepSeek-V2-Lite-Chat-GGUF', rev: '9ee9f1f8f39f673e1022e176d586aef4228f630d', file: 'DeepSeek-V2-Lite-Chat.Q4_K_M.gguf', sha256: '5d33e5f045c7a03351c319aafc8afdad94b69d07bb68f36dc9bb5af340b343a4', cutSha256: 'b0f629d790dbf361a3ce62fdb20a832cbabfd776157e7b649d38456469f692fa', blocks: 3, ranges: true,
    says: { 'deepseek2.attention.q_lora_rank': 0, 'deepseek2.expert_gating_func': 1 },
  },
];

/** The `llamaArgs` of the model called `name`; none for one that is not listed, a user's own file. */
export const llamaArgsOf = (name) => MODELS.find((m) => m.name === name)?.llamaArgs ?? [];

/** The MODELS called `names`, in that order. */
export function pickModels(names) {
  if (!names.length) throw new Error('no model named');
  return names.map((name) => {
    const m = MODELS.find((x) => x.name === name);
    if (!m) throw new Error(`no model ${name}; known: ${MODELS.map((x) => x.name).join(', ')}`);
    return m;
  });
}

/** The SHA256 of a file, in hex. */
export async function sha256(path) {
  const hash = createHash('sha256');
  await pipeline(createReadStream(path), hash);
  return hash.digest('hex');
}

/** curl, resuming a partial file. Its progress goes to stderr. */
const curl = (url, path) => execFileSync('curl', ['-fL', '--retry', '5', '-C', '-', '-o', path, url], { stdio: ['ignore', 'inherit', 'inherit'] });

/**
 * The path of `model`'s file in `dir`, downloaded when it is not there; throws on another hash.
 * One with `blocks` is cut anew from a verified download each time, beside `dir`: CI caches `dir`,
 * and a cut file has no pinned hash to check it by. One with `ranges` is cut out of the published
 * file that `open` reads.
 */
export async function fetchModel({ blocks, says, ...model }, dir, download = curl, open = publishedFile) {
  if (!blocks) return fetchPinned(model, dir, download);
  const work = `${dir}-cut`;
  mkdirSync(work, { recursive: true });
  const path = join(work, `first${blocks}-${model.file}`);
  if (model.ranges) {
    const { size, read } = open(urlOf(model), model.sha256);
    cutRead(read, size, path, blocks, says);
    await checkCut(path, model.cutSha256);
    return path;
  }
  const whole = await fetchPinned(model, work, download);
  cutGguf(whole, statSync(whole).size, path, blocks, says);
  rmSync(whole);
  return path;
}

const urlOf = ({ repo, rev, file }) => `https://huggingface.co/${repo}/resolve/${rev}/${file}`;

async function fetchPinned(model, dir, download) {
  const path = join(dir, model.file);
  if (!existsSync(path)) download(urlOf(model), path);
  await checkHash(path, model.sha256);
  return path;
}

async function checkHash(path, pinned) {
  const got = await sha256(path);
  if (got !== pinned) throw new Error(`${path} has SHA256 ${got}, not ${pinned}`);
}

/** Check a cut by its hash, or without one say what to pin: an annotation on the CI run. */
async function checkCut(path, pinned) {
  if (pinned) return checkHash(path, pinned);
  console.error(`::warning title=models::${path} is not pinned: add cutSha256 '${await sha256(path)}' to its row in bench/models.mjs`);
}

if (process.argv[1]?.endsWith('models.mjs')) {
  const [dir, ...names] = process.argv.slice(2);
  const models = pickModels(names);
  mkdirSync(dir, { recursive: true });
  for (const m of models) console.log(`${m.name}=${await fetchModel(m, resolve(dir))}`);
}
