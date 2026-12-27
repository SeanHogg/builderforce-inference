import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { assertSynapseProduct } from './branding.mjs';
import { mergeProduct } from './lib.mjs';

const read = path => readFileSync(new URL(path, import.meta.url), 'utf8');
const patch = read('../patches/004-synapse-welcome.patch');
const additions = patch.split(/\r?\n/).filter(line => line.startsWith('+')).join('\n');

test('regression: Synapse replaces the sign-in overlay with the project starter', () => {
  const product = mergeProduct({ defaultChatAgent: { provider: {} } }, JSON.parse(read('../product.json')));
  assertSynapseProduct(product);
  assert.throws(() => assertSynapseProduct({ ...product, defaultChatAgent: {} }));
  assert.throws(() => assertSynapseProduct({ ...product, nameLong: 'Code' }));
  assert.match(additions, /command:builderforce\.newAiProject/);
  assert.doesNotMatch(additions, /VS Code|Visual Studio Code|Copilot/);
});

test('regression: fresh Windows installs select the desktop shortcut and retain the opt-out', () => {
  const task = additions.split('\n').find(line => line.startsWith('+Name: "desktopicon";'));
  assert.ok(task);
  assert.doesNotMatch(task, /unchecked/);
  assert.match(task, /CreateDesktopIcon/);
});

test('regression: first launch stays on the starter list instead of opening a featured walkthrough', () => {
  assert.match(patch, /^-.*else if .*showFeaturedWalkthrough.*experimentalOnboarding/m);
  assert.doesNotMatch(additions, /experimentalOnboarding/);
});

test('regression: setup uses the long temporary path resolved by the Windows shell', () => {
  const check = read('./check-bundle.mjs');
  assert.match(check, /const dir = realpathSync\.native\(mkdtempSync\(join\(tmpdir\(\), 'synapse-setup-'/);
  assert.ok(check.includes('/DIR=${dir}') && check.includes("'-InstallDir', dir"));
});

test('regression: retry transient DNS failures fetching extension packages', () => {
  const workflow = read('../../.github/workflows/synapse.yml');
  for (const url of ['$BF_URL', '$SPAWN_URL']) {
    assert.ok(workflow.includes(`curl -fsSL --retry 3 --retry-all-errors "${url}"`));
  }
});

test('regression: Windows Setup and the Start tile belong to Synapse', () => {
  assert.match(additions, /AppPublisher=BuilderForce/);
  assert.match(additions, /AppPublisherURL=https:\/\/builderforce\.ai\//);
  assert.match(additions, /ShortDisplayName="Synapse"/);
  assert.match(additions, /companyName: 'BuilderForce'/);
  assert.doesNotMatch(additions, /code\.visualstudio\.com/);
  assert.match(read('./build.mjs'), /windows-artwork\.ps1/);
});

test('regression: no account provider still completes startup and skips provider registration', () => {
  const account = read('../patches/005-optional-account-provider.patch');
  assert.match(account, /^\+\s*this\.initBarrier\.open\(\);/m);
  assert.match(account, /\+\s*if \(!productService\.defaultChatAgent\) \{\s*\+\s*return;/);
  const smoke = read('./check-shortcut.ps1');
  for (const signal of ['Synapse Welcome starter rendered', 'Synapse BuilderForce activation completed']) {
    assert.ok(smoke.includes(signal));
    assert.ok(additions.includes(signal));
  }
  assert.ok(additions.includes('selectStartEntry:builderforce.newAiProject'));
  assert.ok(!smoke.includes('MainWindowTitle'));
});
