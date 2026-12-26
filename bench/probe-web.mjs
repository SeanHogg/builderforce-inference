// A vendored bfi-web build on one GGUF, in a worker of headless Chrome as its hosts run it:
// prints the answer, exits 1 with the error. A build with `initThreads` gets a thread per core.
// Run: node bench/probe-web.mjs <dir of bfi_web.js> <gguf> <prompt> [max tokens]   (CHROME: the browser)
import { readFileSync, statSync } from 'node:fs';
import { basename, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { inChrome } from '../crates/bfi-web/in-chrome.mjs';

const [dir, gguf, prompt, maxTokens = 32] = process.argv.slice(2);
const limit = process.env.PROBE_LIMIT_MS ?? '900000';
if (!/^[1-9]\d{0,8}$/.test(limit)) {
  console.error(`error: PROBE_LIMIT_MS is "${limit}", not a number of milliseconds`);
  process.exit(1);
}
/** Less than the limit run-probe.mjs gives this process, so that a stall in the browser is reported as one. */
const WAIT_MS = 0.9 * Number(limit);

const PAGE = `<!doctype html><meta charset="utf-8"><script type="module">
const report = (body) => fetch('/result', { method: 'POST', body: JSON.stringify(body) });
const worker = new Worker('/worker.js', { type: 'module' });
worker.onmessage = (e) => report(e.data);
worker.onerror = (e) => report({ error: String(e.message ?? e) });
</script>`;

const WORKER = `
import { runEngine } from '/probe-engine.mjs';
try {
  const mod = await import('/pkg/bfi_web.js');
  await mod.default({ module_or_path: '/pkg/bfi_web_bg.wasm' });
  if (mod.initThreads) await mod.initThreads(navigator.hardwareConcurrency);
  const model = await fetch(${JSON.stringify(`/model/${encodeURIComponent(basename(gguf))}`)});
  let end;
  const { info, text } = await runEngine(mod.BfiEngine, model.body, ${statSync(gguf).size}, ${JSON.stringify(prompt)}, ${Number(maxTokens)}, (finish, tokens) => {
    end = \`ended: \${finish} after \${tokens} tokens\`;
  });
  postMessage({ info, text, end, threads: mod.initThreads ? navigator.hardwareConcurrency : 1 });
} catch (e) {
  postMessage({ error: String(e?.message ?? e) });
}`;

const { error, info, text, end, threads } = await inChrome({
  pages: {
    '/': PAGE,
    '/worker.js': WORKER,
    '/probe-engine.mjs': readFileSync(fileURLToPath(new URL('probe-engine.mjs', import.meta.url)), 'utf8'),
    // the threads build's helper imports its package by directory, which bundlers resolve
    '/pkg/': "export * from '/pkg/bfi_web.js';\nexport { default } from '/pkg/bfi_web.js';",
  },
  dirs: { '/pkg/': resolve(dir), '/model/': dirname(resolve(gguf)) },
  // Shared memory, and so threads, need a cross-origin-isolated page.
  headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp', 'Cross-Origin-Resource-Policy': 'same-origin' },
  args: ['--no-sandbox', '--disable-gpu'],
  timeoutMs: WAIT_MS,
}).catch((e) => ({ error: e.message }));
if (error === undefined) {
  console.error(`loaded ${JSON.stringify(info)}, ${threads} threads`);
  console.log(text);
  // The last line: the answer is whole (run-probe.mjs).
  console.error(end);
} else {
  console.error(`error: ${error}`);
}
process.exit(error === undefined ? 0 : 1);
