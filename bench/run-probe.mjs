// Runs a probe of a build (probe-node.mjs, probe-web.mjs, or a CLI) to its end, or ends it: for
// release-probe.mjs and scripts/family-check.mjs.
import { spawnSync } from 'node:child_process';

import { spawnCapture } from './engines-bench.mjs';

/** The line on stderr that a probe prints last, when its whole answer is on stdout. */
const ENDED = /^ended: \w+ after \S+ tokens\r?\n/m;
const EXIT_MS = 10_000;

/** Kill `child`, started with `detached` where that makes a process group, and all it started (a browser). */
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
 * `exe args`' `{ code, out, err, seconds, killed }`. One without a whole answer after `limitMs`,
 * which it finds in PROBE_LIMIT_MS, is killed: code null. One that has answered gets `exitMs` to
 * exit by itself, with a code that counts. After that it is killed and its answer taken, code 0: a
 * hang in Node's exit, cause not proven. A kill sets `killed`, and says so of `name` in a line of
 * `log`, a warning on the page of a GitHub run (nobody opens a green job), and in the last of `err`.
 */
export async function runProbe(exe, args, env, limitMs, { name = exe, exitMs = EXIT_MS, log = console.log } = {}) {
  let kill;
  const watch = (child) => {
    let [out, err, exit] = ['', ''];
    const end = (why, code) => {
      // One that has exited, and waits here for a process it left behind, has its own code.
      if (child.exitCode === null && child.signalCode === null) kill = { why, code };
      killTree(child);
    };
    const limit = setTimeout(() => end(`no answer after ${limitMs / 1000} s`, null), limitMs);
    child.stdout.on('data', (chunk) => (out += chunk));
    child.stderr.on('data', (chunk) => {
      err += chunk;
      if (exit || !ENDED.test(err)) return;
      clearTimeout(limit);
      exit = setTimeout(() => {
        const whole = out.trim() !== '' && out.endsWith('\n');
        end(`${whole ? 'answered' : 'ended without its text'} and did not exit in ${exitMs / 1000} s`, whole ? 0 : null);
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
  const given = { ...env, PROBE_LIMIT_MS: String(Math.round(limitMs)) };
  const result = await spawnCapture(exe, args, given, limitMs + 6 * exitMs, watch, { detached: process.platform !== 'win32' });
  if (!kill) return { ...result, killed: false };
  const line = `probe killed: ${name}: ${kill.why}`;
  log(`::warning::${line}`);
  return { ...result, code: kill.code, err: `${result.err}${kill.code === 0 ? '' : 'error: '}${line}\n`, killed: true };
}
