import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { assertDesktopProduct } from './branding.mjs';
import { mergeProduct } from './lib.mjs';

const read = path => readFileSync(new URL(path, import.meta.url), 'utf8');
const patch = read('../patches/004-synapse-welcome.patch');
const additions = patch.split(/\r?\n/).filter(line => line.startsWith('+')).join('\n');

test('regression: BuilderForce Desktop replaces the sign-in overlay with the project starter', () => {
  const product = mergeProduct({ defaultChatAgent: { provider: {} } }, JSON.parse(read('../product.json')));
  assertDesktopProduct(product);
  assert.throws(() => assertDesktopProduct({ ...product, defaultChatAgent: {} }));
  assert.throws(() => assertDesktopProduct({ ...product, nameLong: 'Code' }));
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

test('regression: Windows Setup and the Start tile belong to BuilderForce Desktop', () => {
  assert.match(additions, /AppPublisher=BuilderForce/);
  assert.match(additions, /AppPublisherURL=https:\/\/builderforce\.ai\//);
  assert.match(additions, /ShortDisplayName="BuilderForce Desktop"/);
  assert.match(additions, /companyName: 'BuilderForce'/);
  assert.doesNotMatch(additions, /code\.visualstudio\.com/);
  assert.match(read('./build.mjs'), /windows-artwork\.ps1/);
});

test('regression: the renamed app keeps reading the user data folder of existing installs', () => {
  const userData = read('../patches/006-keep-user-data-folder.patch');
  assert.match(userData, /^\+const USER_DATA_FOLDER = 'Synapse';/m);
  assert.match(userData, /^\+\t\tproductName = USER_DATA_FOLDER;/m);
});

test('regression: the renamed app keeps the key name that decrypts existing sign-ins on macOS and Linux', () => {
  const signIns = read('../patches/007-keep-sign-in-key-name.patch');
  assert.match(signIns, /^-\t\tconst name = product\.nameShort;/m);
  assert.match(signIns, /^\+\t\tconst name = 'Synapse';/m);
});

test('regression: an upgrade removes the files and shortcuts installed under the old name', () => {
  const installDelete = patch.slice(patch.indexOf('resources\\app\\Credits_'), patch.indexOf('[UninstallDelete]'));
  for (const old of ['{app}\\Synapse.exe', '{app}\\Synapse.VisualElementsManifest.xml', '{group}\\Synapse.lnk', '{autodesktop}\\Synapse.lnk']) {
    assert.ok(installDelete.includes(`+Type: files; Name: "${old}"`), old);
  }
});

test('regression: no account provider still completes startup and skips provider registration', () => {
  const account = read('../patches/005-optional-account-provider.patch');
  assert.match(account, /^\+\s*this\.initBarrier\.open\(\);/m);
  assert.match(account, /\+\s*if \(!productService\.defaultChatAgent\) \{\s*\+\s*return;/);
  const smoke = read('./check-shortcut.ps1');
  for (const signal of ['BuilderForce Desktop Welcome starter rendered', 'BuilderForce Desktop activation completed']) {
    assert.ok(smoke.includes(signal));
    assert.ok(additions.includes(signal));
  }
  assert.ok(additions.includes('selectStartEntry:builderforce.newAiProject'));
  assert.ok(!smoke.includes('MainWindowTitle'));
});

test('regression: gulp-electron names the Windows executable exactly as Inno expects', () => {
  const patch = read('../patches/007-keep-sign-in-key-name.patch');
  const product = JSON.parse(read('../product.json'));
  assert.equal(product.nameShort + '.exe', 'BuilderForce Desktop.exe');
  assert.match(patch, /^\+\t\tconst packageJsonUpdates: Record<string, unknown> = \{ name: platform === 'win32' \? product\.nameShort : name, version \};$/m);
});

test('regression: with no built-in agent the built-in Chat stays hidden, so BuilderForce is the chat that opens', () => {
  const chat = read('../patches/008-builderforce-is-the-chat.patch');
  assert.match(chat, /if \(!productService\.defaultChatAgent\) \{\r?\n\+\t\t\tChatEntitlementContextKeys\.Setup\.hidden\.bindTo\(this\.contextKeyService\)\.set\(true\);.*\r?\n \t\t\treturn;/);
  assert.equal(JSON.parse(read('../product.json')).defaultChatAgent, null);
});
