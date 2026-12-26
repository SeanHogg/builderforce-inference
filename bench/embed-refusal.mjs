// Throwaway: the official file with <|im_end|> as its end token, as bfi-node and bfi-web answer it.
import { closeSync, copyFileSync, createReadStream, openSync, readSync, statSync, writeSync } from 'node:fs';
import { createRequire } from 'node:module';
import { Readable } from 'node:stream';
import { inWeb } from './embed-hosts.mjs';

const gguf = process.argv[2];
const wrong = `${gguf}.wrong.gguf`;
copyFileSync(gguf, wrong);
const head = Buffer.alloc(16 << 20);
const file = openSync(wrong, 'r+');
readSync(file, head, 0, head.length, 0);
const at = head.indexOf('tokenizer.ggml.eos_token_id') + 'tokenizer.ggml.eos_token_id'.length;
console.log('type', head.readUInt32LE(at), 'end token', head.readUInt32LE(at + 4), '-> 151645');
const id = Buffer.alloc(4);
id.writeUInt32LE(151645);
writeSync(file, id, 0, 4, at + 4);
closeSync(file);

const { BfiEngine } = createRequire(import.meta.url)('../crates/bfi-node/index.js').loadBfiNode(`${process.cwd()}/target/release/bfi_node.node`);
const engine = await BfiEngine.create({ backend: 'cpu' });
await engine.load(Readable.toWeb(createReadStream(wrong)), statSync(wrong).size);
await engine.embed(JSON.stringify({ input: 'hello' })).then(
  () => { throw new Error('embedded'); },
  (e) => console.log('NODE', JSON.stringify({ isError: e instanceof Error, name: e.name, code: e.code, message: e.message })),
);
const chat = await engine.chat(JSON.stringify({ messages: [{ role: 'user', content: 'hi' }], max_tokens: 4 }), () => {});
console.log('NODE chat', chat);
engine.dispose();
await inWeb(wrong, ['hello']).then(() => { throw new Error('embedded'); }, (e) => console.log('WEB', e.message.slice(0, 700)));
