import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

import { hooks } from './addon.mjs';

const { loadBfiNode } = createRequire(import.meta.url)('../index.js');

test('an addon of another build is refused by name, with what to do', () => {
  const dir = mkdtempSync(join(tmpdir(), 'bfi-interface-'));
  try {
    for (const [name, exported, found] of [['old', '{}', 1], ['new', '{ INTERFACE: 99 }', 99]]) {
      const file = join(dir, `${name}.cjs`);
      writeFileSync(file, `module.exports = ${exported};`);
      assert.throws(() => loadBfiNode(file), (e) => {
        assert.ok(e.message.startsWith(`engine_error: ${file} has addon interface ${found}, but index.js needs 2`), e.message);
        assert.equal(e.code, 'addon_mismatch');
        assert.match(e.message, /Install both from the same build/);
        return true;
      });
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

// What an index.js from before the number does: it calls support() without an event function.
test('the addon tells an older index.js the same', () => {
  assert.throws(() => hooks.support(), { message: /^engine_error: index\.js and the addon are from different builds/ });
});
