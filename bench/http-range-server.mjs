// The server of http-range.test.mjs, a worker: the code under test blocks its own thread. It serves
// `workerData` the way the first part of a path names, after a redirect like Hugging Face's.
import { createServer } from 'node:http';
import { parentPort, workerData } from 'node:worker_threads';

const file = Buffer.from(workerData.file);
const partial = (res, from, to, body, length = body.length) => res.writeHead(206, { 'content-range': `bytes ${from}-${to}/${file.length}`, 'content-length': length }).end(body);
let failures = 0;

const ANSWERS = {
  good: (res, from, to) => partial(res, from, to, file.subarray(from, to + 1)),
  'ignores-range': (res) => res.end(file),
  'ignores-range-large': (res) => res.end(Buffer.alloc(1 << 20)),
  'another-range': (res, from, to) => partial(res, from + 1, to + 1, file.subarray(from + 1, to + 2)),
  'fewer-bytes': (res, from, to) => partial(res, from, to, file.subarray(from, to)),
  'refuses-parts': (res) => res.writeHead(403).end(),
  'always-cut-off': (res, from, to) => cutOff(res, from, to),
  'cut-off-once': (res, from, to) => (failures++ ? ANSWERS.good(res, from, to) : cutOff(res, from, to)),
};

/** Two bytes, and the connection closed before the others that were announced. */
function cutOff(res, from, to) {
  res.writeHead(206, { 'content-range': `bytes ${from}-${to}/${file.length}`, 'content-length': to - from + 1 });
  res.write(file.subarray(from, from + 2), () => res.destroy());
}

const server = createServer((req, res) => {
  const [, place, kind] = req.url.split('/');
  if (place === 'resolve') {
    if (kind === 'missing') return res.writeHead(404).end();
    return res.writeHead(302, { location: `/storage/${kind}`, 'x-linked-etag': `"${workerData.sha256}"`, 'x-linked-size': file.length }).end();
  }
  const [, from, to] = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range).map(Number);
  return ANSWERS[kind](res, from, to);
});
server.listen(0, '127.0.0.1', () => parentPort.postMessage(server.address().port));
