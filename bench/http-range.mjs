// Parts of a file on Hugging Face that is too large to download whole (bench/models.mjs, `ranges`).
// Synchronous, as gguf-head.mjs reads: one curl per part.
import { spawnSync } from 'node:child_process';

/** Seconds to wait before each further try. A refusal for too many requests lasts minutes. */
const WAITS = [1, 5, 30, 120];
/** Room for headers and curl's messages beside the bytes asked for. */
const EXTRA = 1 << 16;
const REPORT = '%{stderr}\\nhttp %{http_code} range %header{content-range}\\n';

const sleep = (seconds) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, seconds * 1000);

/** One curl run, at most `most` bytes of answer: `{ body, code, range, fault, passing }`; a `passing` fault may be gone on the next try. */
function attempt(args, most) {
  const r = spawnSync('curl', ['-fsS', '--connect-timeout', '30', '--speed-limit', '1000', '--speed-time', '60', '-w', REPORT, ...args], { maxBuffer: most + EXTRA });
  if (r.error?.code === 'ENOBUFS') return { fault: `sent more than the ${most} bytes asked for`, passing: false };
  if (r.error) throw r.error;
  const said = r.stderr.toString('utf8');
  const [, code, range] = /^http (\d+) range (.*?)\r?$/m.exec(said) ?? [];
  const refused = code >= 400 && code < 500 && code !== '408' && code !== '429';
  return { body: r.stdout, code, range, fault: r.status === 0 ? null : said.trim().split('\n')[0], passing: !refused };
}

function request(url, args, most, waits) {
  for (let i = 0; ; i++) {
    const r = attempt([...args, url], most);
    if (!r.fault) return r;
    if (!r.passing || i === waits.length) throw new Error(`${url}: ${r.fault}`);
    sleep(waits[i]);
  }
}

/**
 * The file at `url` (`/resolve/<revision>/`), `{ size, read(at, length) }`; throws unless Hugging
 * Face says its SHA256 is `sha256`. The bytes read are not checked against that hash, which is the
 * whole file's. `read` throws on anything but exactly the bytes asked for.
 */
export function publishedFile(url, sha256, waits = WAITS) {
  // the answer is a redirect to the storage, and only this one names the file's hash and size
  const head = request(url, ['-I'], EXTRA, waits).body.toString('latin1');
  const linked = (name) => new RegExp(`^x-linked-${name}: *"?([^"\\s]+)`, 'im').exec(head)?.[1];
  if (linked('etag') !== sha256) throw new Error(`${url} has SHA256 ${linked('etag') ?? 'unknown'}, not ${sha256}`);
  const size = Number(linked('size'));
  if (!(size > 0)) throw new Error(`${url}: no size`);
  const read = (at, length) => {
    const asked = `${at}-${at + length - 1}`;
    const { body, code, range } = request(url, ['-L', '-r', asked], length, waits);
    if (code !== '206') throw new Error(`${url}: HTTP ${code} for bytes ${asked}, not a part`);
    if (range !== `bytes ${asked}/${size}` || body.length !== length) throw new Error(`${url}: ${body.length} bytes (${range || 'no range named'}) for bytes ${asked}/${size}`);
    return body;
  };
  return { size, read };
}
