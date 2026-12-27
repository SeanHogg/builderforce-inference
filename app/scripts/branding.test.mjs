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
