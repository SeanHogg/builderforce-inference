// Run: node --test bench/run-probe.test.mjs
// No test counts on a fake probe to start or to exit quickly: a limit that a fake must keep is LONG,
// and a short one is only for a fake that never gets there.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { spawnCapture } from './engines-bench.mjs';
import { probe, toMarkdown } from './release-probe.mjs';
import { runProbe } from './run-probe.mjs';

const ENDED = 'console.error("ended: stop after 1 tokens");';
const ANSWER = `console.log("Paris"); ${ENDED}`;
const HANG = 'setInterval(() => {}, 1000);';
const [LONG, SHORT] = [120_000, 500];

/** A fake probe that runs `code`: its result, and the lines about kills. */
async function run(code, { limitMs = LONG, exitMs = LONG } = {}) {
  const lines = [];
  const result = await runProbe(process.execPath, ['-e', code], process.env, limitMs, { name: 'toy, web', exitMs, log: (line) => lines.push(line) });
  return { ...result, lines };
}

/** Whether the process still runs, given a while to end. */
async function survives(pid) {
  for (let tries = 0; tries < 100; tries++) {
    try {
      process.kill(pid, 0);
    } catch {
      return false;
    }
    await new Promise((next) => setTimeout(next, 100));
  }
  return true;
}

test('a probe that exits by itself keeps its code and output', async () => {
  const { code, out, killed, lines } = await run(ANSWER);
  assert.deepEqual([code, out, killed, lines], [0, 'Paris\n', false, []]);
});

test('regression: a probe that answered and never exits is killed soon, and its answer counts', async () => {
  // regression: the check waited 40 minutes for it, of the job's 45, and then dropped the answer.
  const { code, out, err, killed, lines } = await run(ANSWER + HANG, { exitMs: SHORT });
  assert.deepEqual([code, out, killed], [0, 'Paris\n', true]);
  assert.deepEqual(lines, ['::warning::probe killed: toy, web: answered and did not exit in 0.5 s']);
  assert.equal(err, 'ended: stop after 1 tokens\nprobe killed: toy, web: answered and did not exit in 0.5 s\n');
});

test('a probe that hangs without a whole answer fails', async () => {
  const late = ['no answer after 0.5 s', { limitMs: SHORT }];
  const partial = ['ended without its text and did not exit in 0.5 s', { exitMs: SHORT }];
  for (const [what, code, [why, limits]] of [
    ['nothing', '', late],
    ['text alone', 'console.log("Par");', late],
    ['the last line cut off', 'console.log("Paris"); process.stderr.write("ended: stop after 1");', late],
    ['no text', ENDED, partial],
    ['blank text', `console.log(" "); ${ENDED}`, partial],
    ['text without its final newline', `process.stdout.write("Par"); ${ENDED}`, partial],
  ]) {
    const r = await run(code + HANG, limits);
    assert.deepEqual([r.code, r.killed, r.lines], [null, true, [`::warning::probe killed: toy, web: ${why}`]], what);
    assert.ok(r.err.endsWith(`error: probe killed: toy, web: ${why}\n`), r.err);
  }
});

test('a probe that answered and exits with an error fails', async () => {
  for (const code of [`${ANSWER} process.exitCode = 3;`, `${ANSWER} setTimeout(() => process.exit(3), 200);`]) {
    const r = await run(code);
    assert.deepEqual([r.code, r.killed, r.lines], [3, false, []]);
  }
});

test('a probe that exited with an error fails, also when what it left behind is killed later', async () => {
  // Its child holds the output open. On Windows that child ends with it, and nothing is left to kill.
  const child = `require('node:child_process').spawn(process.execPath, ['-e', '${HANG}'], { stdio: 'inherit' });`;
  const r = await run(`${child} ${ANSWER} process.exit(3);`, { exitMs: 10_000 });
  assert.deepEqual([r.code, r.killed, r.lines], [3, false, []]);
});

test('what a killed probe started is killed with it', async () => {
  // On Windows a child ends with its parent unless it is detached; elsewhere a detached one has a
  // process group of its own.
  const options = `{ stdio: 'ignore', detached: ${process.platform === 'win32'} }`;
  const child = `const c = require('node:child_process').spawn(process.execPath, ['-e', '${HANG}'], ${options});`;
  const r = await run(`${child} console.log(c.pid); ${ENDED} ${HANG}`, { exitMs: SHORT });
  assert.deepEqual([r.code, r.killed], [0, true]);
  assert.ok(Number(r.out) > 0, r.out);
  assert.equal(await survives(Number(r.out)), false, 'the child of a killed probe');
});

test('both probes print the end after the whole text, and nothing after it', () => {
  for (const kind of ['node', 'web']) {
    const source = readFileSync(new URL(`probe-${kind}.mjs`, import.meta.url), 'utf8');
    assert.match(source, /`ended: \\?\$\{finish\} after \\?\$\{tokens\} tokens\\?`/, kind);
    assert.match(source, /console\.log\(text\);\r?\n(\s*\/\/.*\r?\n)*\s*console\.error\(end\);\r?\n(  process\.exit\(0\);|\} else \{)/, kind);
    assert.equal(source.split('console.error(end)').length, 2, kind);
  }
});

test("a probe finds its limit, and the browser's wait ends before it", async () => {
  const { out } = await run(`console.log(process.env.PROBE_LIMIT_MS); ${ENDED}`);
  assert.equal(out, `${LONG}\n`);
  const [, share] = readFileSync(new URL('probe-web.mjs', import.meta.url), 'utf8').match(/^const WAIT_MS = ([\d.]+) \* Number\(limit\);/m);
  assert.ok(share > 0 && share < 1, share);
});

test('regression: a limit that is no number is refused by its name', async () => {
  // regression: an empty one ended the wait at once, as "no result after 0 s".
  const script = fileURLToPath(new URL('probe-web.mjs', import.meta.url));
  for (const limit of ['', 'soon', '0', '-5', '1e99']) {
    const { code, err } = await spawnCapture(process.execPath, [script, 'dir', 'no.gguf', 'Q'], { ...process.env, PROBE_LIMIT_MS: limit }, LONG);
    assert.deepEqual([code, err], [1, `error: PROBE_LIMIT_MS is "${limit}", not a number of milliseconds\n`]);
  }
});

test('the release report does not take a build that answered and never exits for one that ran', async () => {
  const fake = (code) => (_exe, _args, env, limitMs, { name }) => runProbe(process.execPath, ['-e', code], env, limitMs, { name, exitMs: code.includes(HANG) ? SHORT : LONG, log: () => {} });
  const row = async (code) => {
    const result = await probe({ kind: 'web', bin: 'b' }, 'a', '/m/a.gguf', fake(code));
    return [result.ran, toMarkdown([result], { label: 't', kind: 'web', hash: 'h', required: ['a'] }).trimEnd().split('\n').at(-1)];
  };
  assert.deepEqual(await row(ANSWER), [true, '| a | a.gguf | yes | ran | 0 | Paris | - |']);
  assert.deepEqual(await row(ANSWER + HANG), [true, '| a | a.gguf | yes | answered, did not exit | killed | Paris | - |']);
  assert.equal((await row(`${ANSWER} process.exitCode = 3;`))[0], false);
});
