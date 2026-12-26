// Runs a probe of a build (probe-node.mjs, probe-web.mjs, or a CLI) to its end, or ends it: for
// release-probe.mjs and scripts/family-check.mjs.
import { spawnSync } from 'node:child_process';

import { spawnCapture } from './engines-bench.mjs';

/** The line on stderr that a probe prints last, when its whole answer is on stdout. */
const ENDED = /^ended: \w+ after \S+ tokens\r?\n/m;
const EXIT_MS = 10_000;

/** Kill `child`, started with `detached`, and all it started (a browser). */
function killTree(child) {
  if (process.platform === 'win32') {
    spawnSync('taskkill', ['/T', '/F', '/PID', String(child.pid)], { stdio: 'ignore' });
    return;
  }
  try {
    process.kill(-child.pid, 'SIGKILL');
  } catch (e) {
    if (e.code !== 'ESRCH') throw e;
  }
}

/**
 * `exe args`' `{ code, out, err, seconds }`. One without a whole answer after `limitMs` is killed:
 * code null. One that has answered gets `exitMs` to exit by itself, with a code that counts. After
 * that it is killed and its answer taken, code 0: a hang in Node's exit, cause not proven. Each
 * kill is a line of `log`, and the last line of `err`.
 */
export async function runProbe(exe, args, env, limitMs, { exitMs = EXIT_MS, log = console.log } = {}) {
  let killed;
  const watch = (child) => {
    let [out, err, exit] = ['', ''];
    const kill = (why, code) => {
      if (child.exitCode === null && child.signalCode === null) killed = { why, code };
      killTree(child);
    };
    const limit = setTimeout(() => kill(`no answer after ${limitMs / 1000} s`, null), limitMs);
    child.stdout.on('data', (chunk) => (out += chunk));
    child.stderr.on('data', (chunk) => {
      err += chunk;
      if (exit || !ENDED.test(err)) return;
      clearTimeout(limit);
      exit = setTimeout(() => {
        const whole = out.trim() !== '' && out.endsWith('\n');
        kill(`${whole ? 'answered' : 'ended without its text'} and did not exit in ${exitMs / 1000} s`, whole ? 0 : null);
      }, exitMs);
    });
    for (const event of ['close', 'error']) {
      child.once(event, () => {
        clearTimeout(limit);
        clearTimeout(exit);
      });
    }
  };
  // `watch` ends the run, children included; the limit of spawnCapture, which does not, comes later.
  const result = await spawnCapture(exe, args, env, limitMs + 6 * exitMs, watch, { detached: process.platform !== 'win32' });
  if (!killed) return result;
  const line = `probe killed: ${killed.why}`;
  log(line);
  return { ...result, code: killed.code, err: `${result.err}${killed.code === 0 ? '' : 'error: '}${line}\n` };
}
