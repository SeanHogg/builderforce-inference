import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import test from 'node:test';
import { BfiEngine, load, need, options } from './addon.mjs';

// The Vulkan loader finds no driver. This process has not asked it for one yet. Metal and
// DirectX 12 have no such switch: there only the build without GPU support is tested.
process.env.VK_DRIVER_FILES = process.env.VK_ICD_FILENAMES = '/nonexistent/no-driver.json';

const hidden = process.platform === 'linux' ? false : 'a GPU can be hidden from this process only on Vulkan';
const builds = {
  'a machine without a GPU': { skip: hidden, engineOf: () => BfiEngine },
  'a build without GPU support': {
    skip: false,
    engineOf: () => createRequire(import.meta.url)('../index.js').loadBfiNode(need('BFI_NODE_CPU_ADDON')).BfiEngine,
  },
};

for (const [where, { skip, engineOf }] of Object.entries(builds)) {
  test(`regression: ${where} is no_gpu with every model, not a failure`, { ...options, skip }, async () => {
    const Engine = engineOf();
    assert.equal((await Engine.support()).backends.webgpu.supported, false);
    const auto = await Engine.create({ backend: 'auto' });
    const info = await load(auto);
    assert.equal(info.backend, 'cpu');
    assert.equal(info.fallback?.code, 'no_gpu', JSON.stringify(info));
    assert.ok(info.fallback.detail);
    auto.dispose();
    await assert.rejects(Engine.create({ backend: 'webgpu' }), { message: /^webgpu_unavailable: / });

    const cpu = await Engine.create({ backend: 'cpu' });
    assert.equal((await load(cpu)).fallback, undefined, 'it was asked for');
    cpu.dispose();
  });
}
