// A vendored bfi-web build on one GGUF, in a worker of headless Chrome as its hosts run it:
// prints the answer, exits 1 with the error. A build with `initThreads` gets a thread per core.
// Run: node bench/probe-web.mjs <dir of bfi_web.js> <gguf> <prompt>   (CHROME: the browser)
import { spawn } from 'node:child_process';
import { createReadStream, existsSync, mkdtempSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { dirname, extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const [dir, gguf, prompt] = process.argv.slice(2);
const pkg = resolve(dir);
const here = dirname(fileURLToPath(import.meta.url));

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
  const model = await fetch('/model');
  const { info, text } = await runEngine(mod.BfiEngine, model.body, ${statSync(gguf).size}, ${JSON.stringify(prompt)});
  postMessage({ info, text, threads: mod.initThreads ? navigator.hardwareConcurrency : 1 });
} catch (e) {
  postMessage({ error: String(e?.message ?? e) });
}`;

const TYPES = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm' };
// Shared memory, and so threads, need a cross-origin-isolated page.
const ISOLATION = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp', 'Cross-Origin-Resource-Policy': 'same-origin' };

/** The file a URL path names, or null. */
function fileFor(path) {
  if (path === '/model') return gguf;
  if (path === '/probe-engine.mjs') return join(here, 'probe-engine.mjs');
  let file = normalize(join(pkg, path.replace(/^\/pkg\//, '')));
  if (!path.startsWith('/pkg/') || !file.startsWith(pkg)) return null;
  // the threads build's helper imports its package by directory, which bundlers resolve
  if (existsSync(file) && statSync(file).isDirectory()) file = join(file, 'bfi_web.js');
  return existsSync(file) ? file : null;
}

let chrome;
function finish({ error, info, text, threads }) {
  if (error === undefined) {
    console.error(`loaded ${JSON.stringify(info)}, ${threads} threads`);
    console.log(text);
  } else {
    console.error(`error: ${error}`);
  }
  chrome?.kill('SIGKILL');
  process.exit(error === undefined ? 0 : 1);
}

const server = createServer((req, res) => {
  const { pathname } = new URL(req.url, 'http://localhost');
  if (req.method === 'POST' && pathname === '/result') {
    let body = '';
    req.on('data', (c) => (body += c));
    req.on('end', () => finish(JSON.parse(body)));
    return;
  }
  const inline = { '/': ['text/html', PAGE], '/worker.js': ['text/javascript', WORKER] }[pathname];
  if (inline) {
    res.writeHead(200, { ...ISOLATION, 'Content-Type': inline[0] }).end(inline[1]);
    return;
  }
  const file = fileFor(pathname);
  if (!file) {
    res.writeHead(404, ISOLATION).end();
    return;
  }
  res.writeHead(200, { ...ISOLATION, 'Content-Type': TYPES[extname(file)] ?? 'application/octet-stream', 'Content-Length': statSync(file).size });
  createReadStream(file).pipe(res);
});

server.listen(0, '127.0.0.1', () => {
  const profile = mkdtempSync(join(tmpdir(), 'probe-web-'));
  const flags = ['--headless=new', '--no-sandbox', '--disable-gpu', '--no-first-run', `--user-data-dir=${profile}`];
  chrome = spawn(process.env.CHROME || 'google-chrome', [...flags, `http://127.0.0.1:${server.address().port}/`], { stdio: 'ignore' });
  chrome.on('error', (e) => finish({ error: `Chrome did not start: ${e.message}` }));
  chrome.on('exit', (code, signal) => finish({ error: `Chrome exited (${code ?? signal})` }));
});
