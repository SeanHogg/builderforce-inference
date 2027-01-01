// A native base+LoRA smoke of the real `@seanhogg/bfi-node` BfiEngine on this machine:
// Qwen3-0.6B Q8_0 GGUF + the phh/Qwen3-0.6B-TLDR-Lora adapter, both pinned in
// target/native-smoke/ (see docs/bench/native-lora-smoke-2027-01-01.md for the pins).
//
//   node bench/native-lora-smoke.mjs
//
// 1. BfiEngine.fit(base, { loraAdapter: { dir } }) — the CPU memory plan, adapter bytes counted.
// 2. load base-only (modelPath) and base+adapter (modelPath + loraAdapter stream), run the same
//    greedy coding prompt through each, timing the first chunk (TTFT) and the decode.
// 3. Abort a separate long generation after its first chunk.
// Prints one JSON record of everything measured; exits 1 when an assertion fails.
import { createReadStream, readFileSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { cpus, platform, arch, totalmem } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { Readable } from 'node:stream';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const require = createRequire(join(root, 'crates', 'bfi-node', 'index.js'));
const { loadBfiNode } = require(join(root, 'crates', 'bfi-node', 'index.js'));
const { BfiEngine } = loadBfiNode();

const MODEL = join(root, 'target', 'native-smoke', 'models', 'Qwen3-0.6B-Q8_0.gguf');
const ADAPTER_DIR = join(root, 'target', 'native-smoke', 'adapter');
const ADAPTER_WEIGHTS = join(ADAPTER_DIR, 'adapter_model.safetensors');
const adapterConfig = JSON.parse(readFileSync(join(ADAPTER_DIR, 'adapter_config.json'), 'utf8'));

const PROMPT = {
  stream: true,
  temperature: 0,
  max_tokens: 160,
  messages: [
    { role: 'user', content: 'Write a Python function quicksort(xs) that sorts a list. Answer with code only.' },
  ],
};

const results = { artifacts: {}, checks: [] };
const check = (name, ok, detail) => {
  results.checks.push({ name, ok, detail });
  if (!ok) throw new Error(`check failed: ${name}${detail ? ` — ${detail}` : ''}`);
};
const streamFile = (path) => Readable.toWeb(createReadStream(path));

/** One streamed greedy chat: TTFT, decode rate and the completion. */
async function timedChat(engine, request, signal) {
  let first;
  let last;
  let chunks = 0;
  const started = performance.now();
  const completion = JSON.parse(
    await engine.chat(
      JSON.stringify(request),
      () => {
        const now = performance.now();
        first ??= now;
        last = now;
        chunks++;
      },
      signal,
    ),
  );
  const ended = performance.now();
  const tokens = completion.usage?.completion_tokens ?? 0;
  return {
    completion,
    chunks,
    ttftMs: first === undefined ? null : Math.round(first - started),
    totalMs: Math.round(ended - started),
    decodeTokensPerS:
      first !== undefined && last > first && tokens > 1 ? Math.round(((tokens - 1) / ((last - first) / 1000)) * 10) / 10 : null,
  };
}

const support = await BfiEngine.support();
results.machine = {
  platform: `${platform()}/${arch()}`,
  cpu: cpus()[0]?.model,
  ramBytes: totalmem(),
  cpuBackend: { simd: support.backends.cpu.simd, threads: support.backends.cpu.threads },
};
results.artifacts.baseGguf = { path: MODEL, bytes: statSync(MODEL).size };
results.artifacts.adapter = {
  dir: ADAPTER_DIR,
  weightsBytes: statSync(ADAPTER_WEIGHTS).size,
  config: { r: adapterConfig.r, lora_alpha: adapterConfig.lora_alpha, target_modules: adapterConfig.target_modules },
};

// 1. fit: the CPU plan of base + adapter (the adapter read from `dir`).
const fit = await BfiEngine.fit(MODEL, { loraAdapter: { dir: ADAPTER_DIR, architecture: 'qwen3' } });
results.fit = fit;
check('fit.device is cpu', fit.device === 'cpu', fit.device);
check('fit fits', fit.fits === true);
check('fit architecture qwen3', fit.architecture === 'qwen3', fit.architecture);
check('fit counts adapter file bytes', fit.breakdown.loraAdapterBytes > 0, String(fit.breakdown.loraAdapterBytes));
check('fit counts adapter merge bytes', fit.breakdown.loraMergeBytes > 0, String(fit.breakdown.loraMergeBytes));
check(
  'fit needBytes accounts for weights + merge',
  fit.needBytes >= fit.breakdown.weightsBytes + fit.breakdown.loraMergeBytes,
  `need ${fit.needBytes} weights ${fit.breakdown.weightsBytes} merge ${fit.breakdown.loraMergeBytes}`,
);

// 2a. base only.
const base = await BfiEngine.create({ backend: 'cpu' });
const baseInfo = await base.load(streamFile(MODEL), statSync(MODEL).size, undefined, { modelPath: MODEL });
results.baseLoad = { arch: baseInfo.arch, backend: baseInfo.backend, contextTokens: baseInfo.contextTokens, loraAdapter: baseInfo.loraAdapter ?? null };
check('base load has no adapter', baseInfo.loraAdapter === undefined);
results.baseRun = await timedChat(base, PROMPT);
check('base run finished', ['stop', 'length'].includes(results.baseRun.completion.choices?.[0]?.finish_reason), results.baseRun.completion.choices?.[0]?.finish_reason);
base.unload();
base.dispose();

// 2b. base + adapter (the adapter's safetensors streamed BEFORE the base, per the contract).
const adapted = await BfiEngine.create({ backend: 'cpu' });
const adaptedInfo = await adapted.load(streamFile(MODEL), statSync(MODEL).size, undefined, {
  modelPath: MODEL,
  loraAdapter: {
    chunks: streamFile(ADAPTER_WEIGHTS),
    totalBytes: statSync(ADAPTER_WEIGHTS).size,
    config: adapterConfig,
    architecture: 'qwen3',
  },
});
results.adaptedLoad = { arch: adaptedInfo.arch, backend: adaptedInfo.backend, loraAdapter: adaptedInfo.loraAdapter };
check('adapter merged at load', adaptedInfo.loraAdapter?.rank === adapterConfig.r, JSON.stringify(adaptedInfo.loraAdapter));
check(
  'adapter scale is alpha/r',
  adaptedInfo.loraAdapter?.scale === adapterConfig.lora_alpha / adapterConfig.r,
  JSON.stringify(adaptedInfo.loraAdapter),
);
check('adapter targeted tensors', adaptedInfo.loraAdapter?.targets > 0, String(adaptedInfo.loraAdapter?.targets));
results.adaptedRun = await timedChat(adapted, PROMPT);
check(
  'adapted run finished',
  ['stop', 'length'].includes(results.adaptedRun.completion.choices?.[0]?.finish_reason),
  results.adaptedRun.completion.choices?.[0]?.finish_reason,
);

// 3. Abort a long generation after its first chunk.
const ac = new AbortController();
let abortChunks = 0;
const abortStarted = performance.now();
const long = adapted.chat(
  JSON.stringify({ ...PROMPT, max_tokens: 2048 }),
  () => {
    abortChunks++;
    ac.abort();
  },
  ac.signal,
);
await long.then(
  () => {
    throw new Error('check failed: the long generation was not aborted');
  },
  (e) => check('abort after first chunk rejects "aborted"', e.message === 'aborted', e.message),
);
results.abortRun = { chunks: abortChunks, ms: Math.round(performance.now() - abortStarted) };
check('abort landed after its first chunk', abortChunks === 1, String(abortChunks));
adapted.unload();
adapted.dispose();

const text = (run) => run.completion.choices?.[0]?.message?.content ?? '';
results.baseRun.text = text(results.baseRun);
results.adaptedRun.text = text(results.adaptedRun);
for (const key of ['baseRun', 'adaptedRun']) {
  const { completion, ...rest } = results[key];
  results[key] = { ...rest, usage: completion.usage, finishReason: completion.choices?.[0]?.finish_reason, text: rest.text };
}
console.log(JSON.stringify(results, null, 2));
