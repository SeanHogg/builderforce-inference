import { test } from 'node:test';
import assert from 'node:assert/strict';
import { appRootPath, bfiBinaryName, bfiBundleFiles, builtinExtensionsPath, BUNDLED_MODEL, missingBfiFiles } from './lib.mjs';
import { pickModels } from '../../bench/models.mjs';

test('appRootPath is resources/app, the parent of the built-in extensions folder', () => {
  assert.deepEqual(appRootPath('win32', 'x64'), ['VSCode-win32-x64', 'resources', 'app']);
  assert.deepEqual(appRootPath('linux', 'x64'), ['VSCode-linux-x64', 'resources', 'app']);
  assert.deepEqual(appRootPath('darwin', 'x64'), ['VSCode-darwin-x64', 'BuilderForce Desktop.app', 'Contents', 'Resources', 'app']);
  for (const [p, a] of [['win32', 'x64'], ['linux', 'x64'], ['darwin', 'arm64']]) {
    assert.deepEqual(builtinExtensionsPath(p, a), [...appRootPath(p, a), 'extensions']);
  }
});

test('the bundled bfi lives at <appRoot>/bfi/bfi[.exe] with its notices (the extension contract)', () => {
  assert.equal(bfiBinaryName('win32'), 'bfi.exe');
  assert.equal(bfiBinaryName('darwin'), 'bfi');
  assert.equal(bfiBinaryName('linux'), 'bfi');
  assert.deepEqual(bfiBundleFiles('win32'), ['bfi/bfi.exe', 'bfi/LICENSE', 'bfi/THIRD_PARTY_NOTICES', 'bfi/NOTICE.md', 'bfi/models/Bonsai-1.7B-Q1_0.gguf', 'bfi/models/LICENSE', 'bfi/models/NOTICE.txt']);
  assert.deepEqual(bfiBundleFiles('linux'), ['bfi/bfi', 'bfi/LICENSE', 'bfi/THIRD_PARTY_NOTICES', 'bfi/NOTICE.md', 'bfi/models/Bonsai-1.7B-Q1_0.gguf', 'bfi/models/LICENSE', 'bfi/models/NOTICE.txt']);
});

test('missingBfiFiles reports what is absent and accepts Windows separators', () => {
  assert.deepEqual(missingBfiFiles('win32', ['bfi\\bfi.exe', 'bfi\\LICENSE', 'bfi\\THIRD_PARTY_NOTICES', 'bfi\\NOTICE.md', 'bfi\\models\\Bonsai-1.7B-Q1_0.gguf', 'bfi\\models\\LICENSE', 'bfi\\models\\NOTICE.txt']), []);
  assert.deepEqual(missingBfiFiles('linux', ['./bfi/bfi', 'bfi/LICENSE']), ['bfi/THIRD_PARTY_NOTICES', 'bfi/NOTICE.md', 'bfi/models/Bonsai-1.7B-Q1_0.gguf', 'bfi/models/LICENSE', 'bfi/models/NOTICE.txt']);
  assert.deepEqual(missingBfiFiles('darwin', []), ['bfi/bfi', 'bfi/LICENSE', 'bfi/THIRD_PARTY_NOTICES', 'bfi/NOTICE.md', 'bfi/models/Bonsai-1.7B-Q1_0.gguf', 'bfi/models/LICENSE', 'bfi/models/NOTICE.txt']);
  // A Windows binary name does not satisfy a Unix bundle.
  assert.deepEqual(missingBfiFiles('linux', ['bfi/bfi.exe', 'bfi/LICENSE', 'bfi/THIRD_PARTY_NOTICES', 'bfi/NOTICE.md', 'bfi/models/Bonsai-1.7B-Q1_0.gguf', 'bfi/models/LICENSE', 'bfi/models/NOTICE.txt']), ['bfi/bfi']);
});

test('the bundled model is a whole file pinned by revision and SHA256', () => {
  const [model] = pickModels([BUNDLED_MODEL]);
  assert.match(model.rev, /^[0-9a-f]{40}$/);
  assert.match(model.sha256, /^[0-9a-f]{64}$/);
  assert.equal(model.blocks, undefined);
});
