// The two shell wrappers CI runs the Rust tests through, against a stand-in `cargo`.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { spawnSync } from 'node:child_process';
import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { after, test } from 'node:test';

const script = (name) => fileURLToPath(new URL(name, import.meta.url));

test('regression: the AVX2 emulator runs stored groups with a YAML-safe Rust module filter', () => {
  // A plain YAML value ending in :: stops GitHub from loading the workflow.
  const workflow = readFileSync(script('../.github/workflows/cpu-kernels.yml'), 'utf8').replaceAll('\r\n', '\n');
  assert.match(workflow, /BFI_WEIGHT_LAYOUT: groups\n +run: \|\n +bash scripts\/retry-emulator-abort\.sh bash scripts\/cargo-test-at-least\.sh 6 --release -p bfi-core --lib -- interleaved::tests::\n/);
});

const dirs = [];
after(() => dirs.forEach((d) => rmSync(d, { recursive: true, force: true })));

/** Runs `args` with a `cargo` whose nth call prints `calls[n]`'s text and exits with its status. */
function withCargo(calls, args) {
  const dir = mkdtempSync(join(tmpdir(), 'bfi-cargo-'));
  dirs.push(dir);
  calls.forEach(([text, status], i) => {
    writeFileSync(join(dir, `${i}.txt`), text);
    writeFileSync(join(dir, `${i}.status`), String(status));
  });
  writeFileSync(join(dir, 'calls'), '0');
  const cargo = `#!/usr/bin/env bash
cd "$(dirname "$0")"; n=$(cat calls); echo $((n + 1)) > calls
cat "$n.txt"; exit "$(cat "$n.status")"
`;
  writeFileSync(join(dir, 'cargo'), cargo);
  chmodSync(join(dir, 'cargo'), 0o755);
  const env = { ...process.env, PATH: dir + delimiter + process.env.PATH };
  const run = spawnSync('bash', args, { env, encoding: 'utf8' });
  return { ...run, calls: Number(readFileSync(join(dir, 'calls'), 'utf8')) };
}

const result = (n) => `test result: ok. ${n} passed; 0 failed; 0 ignored\n`;
const atLeast = (text, least, status = 0) =>
  withCargo([[text, status]], [script('cargo-test-at-least.sh'), String(least), '-p', 'x']);

test('the passed tests of every binary are added up', () => {
  assert.equal(atLeast(result(3) + result(4), 7).status, 0);
  assert.equal(atLeast(result(3) + result(4), 8).status, 1);
});

test('regression: a test that skipped itself does not count, however often it says so', () => {
  const skips = 'SKIPPED a::one: no i8mm\nSKIPPED a::one: no dotprod: at all\ntest b ... SKIPPED a::two: no GPU\n';
  assert.equal(atLeast(skips + result(5), 3).status, 0);
  const short = atLeast(skips + result(5), 4);
  assert.equal(short.status, 1);
  assert.match(short.stdout, /::error::only 3 tests ran/);
});

test('a failed cargo test fails, whatever the count', () => {
  assert.notEqual(atLeast(result(9), 1, 101).status, 0);
});

const ABORT = 'Non-fixed application mmap request overlapping with existing Pin mapping. Please refer to pinos.log\n';
const retried = (calls) => withCargo(calls, [script('retry-emulator-abort.sh'), 'cargo', 'test']);

test('an emulator abort is run again, with a warning', () => {
  const run = retried([[ABORT, 127], [result(2), 0]]);
  assert.deepEqual([run.status, run.calls], [0, 2]);
  assert.match(run.stdout, /::warning::.*retry 1 of 2/);
});

test('three aborts in a row fail', () => {
  const run = retried([[ABORT, 127], [ABORT, 127], [ABORT, 127], [result(2), 0]]);
  assert.deepEqual([run.status, run.calls], [127, 3]);
});

test('a test failure is never run again, nor any other failure', () => {
  for (const text of ['test a ... FAILED\n', `test a ... FAILED\n${ABORT}`, 'error: could not compile\n']) {
    const run = retried([[text, 101], [result(2), 0]]);
    assert.deepEqual([run.status, run.calls], [101, 1], text);
  }
});

// `cargo test` builds every example and test of a crate, so one that needs the GPU feature must
// say so in Cargo.toml, or gate the code itself. Otherwise the builds without that feature break.
test('examples and tests that use GPU-only code declare the feature', () => {
  const GPU_ONLY = /\bbfi_core::(resident|kernels)\b|\bload_resident_model\b|\bQwen3Resident|\bcubecl::/;
  const crates = new URL('../crates/', import.meta.url);
  const undeclared = [];
  let checked = 0;
  for (const crate of fs.readdirSync(crates)) {
    const manifest = new URL(`${crate}/Cargo.toml`, crates);
    if (!fs.existsSync(manifest)) continue;
    const targets = fs.readFileSync(manifest, 'utf8').split(/^(?=\[)/m);
    for (const [dir, kind] of [['examples', 'example'], ['tests', 'test']]) {
      const folder = new URL(`${crate}/${dir}/`, crates);
      if (!fs.existsSync(folder)) continue;
      for (const file of fs.readdirSync(folder).filter((f) => f.endsWith('.rs'))) {
        const source = fs.readFileSync(new URL(file, folder), 'utf8');
        if (!GPU_ONLY.test(source) || /cfg\(.*feature = "(webgpu|test-hooks)"/.test(source)) continue;
        checked += 1;
        const name = `name = "${file.slice(0, -3)}"`;
        const declared = targets.some(
          (t) => t.startsWith(`[[${kind}]]`) && t.includes(name) && /^required-features = .*"(webgpu|test-hooks)"/m.test(t),
        );
        if (!declared) undeclared.push(`${crate}/${dir}/${file}`);
      }
    }
  }
  assert.ok(checked > 0, 'found no GPU-only example or test: has the pattern gone stale?');
  assert.deepEqual(undeclared, [], 'add [[example]] or [[test]] with required-features to the crate\'s Cargo.toml');
});
