// A vendored bfi-node build on one GGUF: prints the answer, exits 1 with the error.
// Run: node bench/probe-node.mjs <package dir> <gguf> <prompt>
import { createReadStream, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { Readable } from 'node:stream';

import { runEngine } from './probe-engine.mjs';

const [dir, gguf, prompt] = process.argv.slice(2);
try {
  const { BfiEngine } = createRequire(import.meta.url)(join(resolve(dir), 'index.js')).loadBfiNode();
  const { info, text, finish } = await runEngine(BfiEngine, Readable.toWeb(createReadStream(gguf)), statSync(gguf).size, prompt);
  console.error(`loaded ${JSON.stringify(info)}`);
  console.error(`finish_reason ${finish}`);
  console.log(text);
  process.exit(0);
} catch (e) {
  console.error(`error: ${e?.message ?? e}`);
  process.exit(1);
}
