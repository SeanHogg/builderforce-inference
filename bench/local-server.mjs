// JSON requests to an engine's server on this machine, for the scripts that compare bfi with it.
// Node's fetch gives up when a response has no headers after 5 minutes; llama-server sends them
// after it has read the prompt, which takes longer for thousands of tokens on float weights.
import { request } from 'node:http';

/** The most one request may take: past-8k on float weights at 5 tokens per second. */
export const REQUEST_LIMIT_MS = 45 * 60_000;

/** POST `body` as JSON to `path` on local `port` and parse the answer; throws on an HTTP error and after `limitMs`. */
export function postJson(port, path, body, limitMs = REQUEST_LIMIT_MS) {
  return new Promise((resolve, reject) => {
    const req = request({ host: '127.0.0.1', port, path, method: 'POST', headers: { 'content-type': 'application/json' } }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('error', reject);
      res.on('end', () => {
        const text = Buffer.concat(chunks).toString('utf8');
        if (res.statusCode !== 200) return reject(new Error(`${path}: HTTP ${res.statusCode} ${text}`));
        try {
          resolve(JSON.parse(text));
        } catch (e) {
          reject(new Error(`${path}: ${e.message}`));
        }
      });
    });
    const timer = setTimeout(() => req.destroy(new Error(`${path}: no answer within ${limitMs / 1000} s`)), limitMs);
    req.on('close', () => clearTimeout(timer));
    req.on('error', reject);
    req.end(JSON.stringify(body));
  });
}
