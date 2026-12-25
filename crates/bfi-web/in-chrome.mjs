/**
 * Runs a page in headless Chrome and returns the JSON it POSTs to `/result`: how the
 * artifacts are proven in a real browser. `CHROME` overrides the browser path.
 */
import { spawn } from 'node:child_process';
import { createReadStream, existsSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { dirname, extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const TYPES = { '.js': 'text/javascript', '.wasm': 'application/wasm' };

/** The bfi-web crate, or a path in it. */
export const inCrate = (...parts) => join(dirname(fileURLToPath(import.meta.url)), ...parts);

function chromePath() {
  const found = [
    process.env.CHROME,
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    '/usr/bin/google-chrome',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ].filter(Boolean).find((p) => existsSync(p));
  if (!found) throw new Error('no Chrome found — set CHROME');
  return found;
}

/**
 * `pages`: the text served at each path (`/` is opened). `dirs`: a directory under a URL
 * prefix ending in `/`. `args`: more Chrome flags. Rejects after `timeoutMs`.
 */
export function inChrome({ pages, dirs = {}, headers = {}, args = [], timeoutMs = 120_000 }) {
  const browser = chromePath();
  const answer = (pathname) => {
    const page = pages[pathname];
    if (page !== undefined) return { type: pathname === '/' ? 'text/html' : TYPES['.js'], bytes: Buffer.byteLength(page), send: (res) => res.end(page) };
    const prefix = Object.keys(dirs).find((p) => pathname.startsWith(p));
    const file = prefix && normalize(join(dirs[prefix], pathname.slice(prefix.length)));
    if (!file || !file.startsWith(normalize(dirs[prefix])) || !existsSync(file)) return undefined;
    // Streamed: a model may be larger than one Buffer.
    return { type: TYPES[extname(file)] ?? 'application/octet-stream', bytes: statSync(file).size, send: (res) => createReadStream(file).pipe(res) };
  };
  return new Promise((resolve, reject) => {
    let chrome;
    let timer;
    const finish = (settle, value) => {
      clearTimeout(timer);
      chrome?.kill();
      server.close();
      server.closeAllConnections();
      settle(value);
    };
    const server = createServer((req, res) => {
      const { pathname } = new URL(req.url, 'http://localhost');
      if (req.method === 'POST' && pathname === '/result') {
        let body = '';
        req.on('data', (c) => (body += c));
        req.on('end', () => {
          res.end('ok');
          finish(resolve, JSON.parse(body));
        });
        return;
      }
      const found = answer(pathname);
      if (!found) return void res.writeHead(404, headers).end();
      res.writeHead(200, { ...headers, 'Content-Type': found.type, 'Content-Length': found.bytes });
      found.send(res);
    });
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      const profile = `--user-data-dir=${join(tmpdir(), `bfi-in-chrome-${port}`)}`;
      const url = `http://127.0.0.1:${port}/`;
      chrome = spawn(browser, ['--headless=new', '--no-first-run', profile, ...args, url], { stdio: 'ignore' });
      timer = setTimeout(() => finish(reject, new Error(`no result after ${timeoutMs / 1000} s`)), timeoutMs);
    });
  });
}
