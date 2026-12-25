// Run: node --test bench/parity-llama.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, readlinkSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import { controlServers, plainToken, singleVariantServer, stepRequest } from './parity-llama.mjs';
import { CONTROLS } from './parity-verdict.mjs';

/** Run `fn(server, root)` on a made-up release directory holding `files`. */
function withRelease(files, fn) {
  const root = mkdtempSync(join(tmpdir(), 'parity-llama-test-'));
  try {
    const release = join(root, 'release');
    mkdirSync(release);
    for (const f of ['llama-server', ...files]) writeFileSync(join(release, f), f);
    fn(join(release, 'llama-server'), root);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

test('regression: the sampled token is a plain ASCII word, never partial UTF-8 or an end token', () => {
  // regression: a sampled token that is incomplete UTF-8 made llama-server leave
  // completion_probabilities out, and a correct engine was reported as an ERROR.
  const word = { id: 5, piece: ' is' };
  const unfit = [{ id: 6, piece: [0xe2, 0x96] }, { id: 7, piece: '</s>' }, { id: 8, piece: '<|end|>' }, { id: 9, piece: 'é' }, { id: 10, piece: '' }];
  assert.equal(plainToken([{ id: 1, piece: '<s>' }, { id: 4, piece: 'The' }, word, ...unfit]), 5);
  assert.throws(() => plainToken(unfit), /no plain ASCII word token/);
});

test('a step biases only the sampler, to the plain token, and bans no end token', () => {
  const body = stepRequest([1, 2], 5);
  assert.deepEqual(body.logit_bias, [[5, 1e9]]);
  assert.deepEqual([body.prompt, body.n_predict], [[1, 2], 1]);
  assert.equal('ignore_eos' in body, false);
  assert.equal('post_sampling_probs' in body, false, 'the reported log-probs stay raw');
});

test('singleVariantServer copies the release with one CPU library and leaves the original alone', () => {
  const libs = ['libggml-cpu-x64.so', 'libggml-cpu-piledriver.so', 'libggml-cpu-haswell.so'];
  withRelease([...libs, 'libggml-base.so.0'], (server, root) => {
    const copy = singleVariantServer(server, 'piledriver', join(root, 'copy'));
    assert.equal(readFileSync(copy, 'utf8'), 'llama-server');
    assert.deepEqual(readdirSync(dirname(copy)).sort(), ['libggml-base.so.0', 'libggml-cpu-piledriver.so', 'llama-server']);
    assert.equal(readdirSync(dirname(server)).length, 5);
  });
});

test('singleVariantServer keeps library links inside the copy', { skip: process.platform === 'win32' && 'links need a privilege on Windows' }, () => {
  withRelease(['libggml-cpu-piledriver.so', 'libggml.so.0.1'], (server, root) => {
    symlinkSync('libggml.so.0.1', join(dirname(server), 'libggml.so.0'));
    const copy = singleVariantServer(server, 'piledriver', join(root, 'copy'));
    assert.equal(readlinkSync(join(dirname(copy), 'libggml.so.0')), 'libggml.so.0.1');
  });
});

test('a control whose CPU library is missing carries the error, the others the given server', () => {
  withRelease(['libggml-cpu-haswell.so'], (server, root) => {
    const controls = controlServers(server, root);
    assert.deepEqual(controls.map((c) => c.name), CONTROLS.map((c) => c.name));
    for (const c of controls) {
      if (c.cpuVariant) assert.match(c.error, /no ggml-cpu-piledriver library beside .*\(found: haswell\)/);
      else assert.deepEqual([c.server, c.error], [server, undefined]);
    }
  });
});
