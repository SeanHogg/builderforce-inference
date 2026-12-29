// Creates the macOS .dmg from the (already signed) BuilderForce Desktop.app directory.
//   node app/scripts/make-dmg.mjs <dir containing BuilderForce Desktop.app> <output.dmg>
import { spawnSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { PRODUCT_NAME } from './lib.mjs';

const ATTEMPTS = 3;
const WAIT_MS = 10_000;
/** What hdiutil prints while Spotlight or XProtect still holds the volume. Only this is worth another attempt. */
const BUSY = /^hdiutil: create failed - Resource busy\s*$/m;

const hdiutil = (args) => spawnSync('hdiutil', args, { stdio: ['ignore', 'inherit', 'pipe'], encoding: 'utf8' });
const sleep = (ms) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);

/** `run`, `wait` and `log` are replaced in tests. */
export function makeDmg(appDir, dmg, { run = hdiutil, wait = sleep, log = console.error } = {}) {
  for (let attempt = 1; ; attempt += 1) {
    const r = run(['create', '-volname', PRODUCT_NAME, '-srcfolder', appDir, '-ov', '-format', 'UDZO', dmg]);
    const stderr = (r.stderr ?? '').trim();
    if (stderr) log(stderr);
    log(`hdiutil create, attempt ${attempt} of ${ATTEMPTS}: ${r.status === 0 ? 'ok' : `failed (exit ${r.status ?? r.error?.message})`}`);
    if (r.status === 0) return;
    if (attempt === ATTEMPTS || !BUSY.test(stderr)) throw new Error(`hdiutil failed (exit ${r.status ?? r.error?.message})${stderr ? `: ${stderr}` : ''}`);
    wait(WAIT_MS);
  }
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [appDir, dmg] = process.argv.slice(2);
  if (!appDir || !dmg) { console.error('usage: make-dmg.mjs <app dir> <output.dmg>'); process.exit(1); }
  makeDmg(appDir, dmg);
}
