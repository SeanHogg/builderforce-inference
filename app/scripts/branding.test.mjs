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

test('regression: only the Desktop .30 tag push pins the verified .357 VSIX before Marketplace lookup', () => {
  const flow = read('../../.github/workflows/synapse.yml').replaceAll('\r\n', '\n');
  const guard = 'elif [[ "$GITHUB_EVENT_NAME" == push && "$GITHUB_REF" == refs/tags/synapse-v2026.12.30 ]]; then';
  const start = flow.indexOf(guard);
  const end = flow.indexOf('elif [[ -n "$BF_URL" ]]');
  assert.ok(flow.includes('inputs.builderforce_vsix_url || vars.BUILDERFORCE_VSIX_URL'));
  assert.ok(flow.includes('if [[ "$VERIFY_ONLY" == true && -n "$BF_CI_TAG" ]]; then'));
  const draft = flow.indexOf('gh release download "$BF_CI_TAG"');
  assert.ok(draft >= 0 && draft < start && start < end);
  const pin = flow.slice(start, end);
  assert.ok(pin.includes('https://open-vsx.org/api/builderforce/builderforce-ai/2026.11.357/file/builderforce.builderforce-ai-2026.11.357.vsix'));
  assert.ok(pin.includes('90a9fd24251784e34c5efa647ee005659f7b58129d5d762541925e0d22c7359e'));
  assert.match(pin, /curl -fsSL --retry 3 --retry-all-errors .* -o "\$vsix"\n +node -e .*createHash\("sha256"\).*\.equal\(digest, process\.argv\[2\]\).* "\$vsix" "\$sha256"/);
});

test('regression: Desktop .30 uses separate macOS 15 runners for Apple Silicon and Intel', () => {
  const workflow = read('../../.github/workflows/synapse.yml');
  assert.ok(workflow.includes('- { os: macos-15, platform: darwin, arch: arm64 }'));
  assert.ok(workflow.includes('- { os: macos-15-intel, platform: darwin, arch: x64 }'));
});
