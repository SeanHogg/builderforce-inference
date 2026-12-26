// The addon built with `--features test-hooks`, and the toy model bfi-engine's
// tests/device_lost.rs writes. Each test file is a process of its own: a process has one
// GPU device, and these tests kill it.
import { createReadStream, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { Readable } from 'node:stream';

const require = createRequire(import.meta.url);
export const need = (name) => process.env[name] ?? assertMissing(name);
const assertMissing = (name) => {
  throw new Error(`${name} is not set (see .github/workflows/gpu-kernels.yml)`);
};

const addon = need('BFI_NODE_ADDON');
export const hooks = require(addon);
export const { BfiEngine } = require('../index.js').loadBfiNode(addon);

export const toyBytes = () => statSync(need('BFI_TOY_GGUF')).size;
export const toyStream = () => Readable.toWeb(createReadStream(need('BFI_TOY_GGUF')));
export const load = (engine) => engine.load(toyStream(), toyBytes());

export const request = (maxTokens) =>
  JSON.stringify({ stream: true, max_tokens: maxTokens, temperature: 0, messages: [{ role: 'user', content: 'hi' }] });

/** A test fails instead of waiting for a promise that never settles. */
export const options = { timeout: 120_000 };
