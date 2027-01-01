import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { actions, assertWelcomeCommands, messages, welcomeSources } from './welcome.mjs';

const patch = readFileSync(new URL('../patches/004-synapse-welcome.patch', import.meta.url), 'utf8');
const additions = patch.split(/\r?\n/).filter(line => line.startsWith('+')).map(line => line.slice(1));
const original = [
  "import { localize } from '../../../../nls.js';",
  'export const startEntries: GettingStartedStartEntryContent = [',
  additions.find(line => line.includes("id: 'builderforce.newAiProject'")),
].join('\n');
const page = ['limit: 10,', additions.find(line => line.includes('selectStartEntry:builderforce.newAiProject'))].join('\n');

test('regression: every native Welcome action has a label and description in each supported language', () => {
  assert.deepEqual(Object.keys(messages).sort(), ['de', 'en', 'es', 'fr', 'zh']);
  for (const [language, catalog] of Object.entries(messages)) {
    assert.equal(new Set(actions.map(({ key }) => catalog[key]?.[0])).size, actions.length);
    for (const { key } of actions) {
      assert.equal(catalog[key]?.length, 2, language + '.' + key);
      assert.ok(catalog[key].every(value => value.trim()), language + '.' + key);
    }
  }
});

test('regression: native Start dispatches the correct use case before the original starter and keeps file actions', () => {
  const result = welcomeSources(original, page);
  const entries = [...result.content.matchAll(/command: 'command:builderforce\.([^'?]+)(?:\?([^']+))?'/g)];
  const calls = entries.map(([, id, query]) => [id, ...(query ? JSON.parse(decodeURIComponent(query)) : [])]);
  assert.deepEqual(calls, [
    ['trainingCoach', 'offline'], ['trainingCoach', 'online'], ['newAiProject', 'ai-optimization'],
    ['newSession'], ['selectProject'],
  ]);
  assert.ok(result.content.indexOf("id: 'builderforce.newAiProject'") > entries.at(-1).index);
  assert.ok(result.page.includes('limit: startEntries.length'));
  for (const { key } of actions) {
    assert.ok(result.content.includes('title: synapseLabels.' + key + '[0]'));
    assert.ok(result.content.includes('description: synapseLabels.' + key + '[1]'));
    assert.ok(result.page.includes('selectStartEntry:synapse.' + key + '"'));
  }
  assert.ok(result.page.includes('selectStartEntry:builderforce.newAiProject'));
});

test('regression: an upstream change cannot silently drop a Welcome action', () => {
  assert.throws(() => welcomeSources('', page), /Welcome anchor/);
  assert.throws(() => welcomeSources(original, 'limit: 10,'), /Welcome anchor/);
  assert.throws(() => welcomeSources(original, page + page), /Welcome anchor/);
});

test('packaging rejects an older BuilderForce VSIX and accepts both coach actions with one command', () => {
  const commands = ['newAiProject', 'newSession', 'selectProject'].map(name => ({ command: 'builderforce.' + name }));
  const manifest = { version: '1.0.0', contributes: { commands } };
  assert.throws(() => assertWelcomeCommands(manifest), /VSIX 1\.0\.0 lacks Synapse Welcome commands: builderforce\.trainingCoach\. Supply an updated/);
  commands.push({ command: 'builderforce.trainingCoach' });
  assertWelcomeCommands(manifest);
  for (const omitted of commands) {
    const partial = commands.filter(item => item !== omitted);
    assert.throws(() => assertWelcomeCommands({ contributes: { commands: partial } }), error => error.message.includes(omitted.command));
  }
  assert.throws(() => assertWelcomeCommands({}), /lacks Synapse Welcome commands/);
});
