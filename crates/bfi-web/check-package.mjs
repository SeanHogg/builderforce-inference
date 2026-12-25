#!/usr/bin/env node
// Every file package.json ships was built and is in `npm pack`: the checks scripts/npm-publish.mjs
// makes before it publishes, for a build that publishes nothing (no npm token needed).
//
//   node crates/bfi-web/check-package.mjs     after `npm run build` and `npm run build:threads`
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync, rmSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { copyNotices } from '../../scripts/notices.mjs';
import { missingFiles, missingFromPack, strayGitignores } from '../../scripts/npm-publish.mjs';

const dir = dirname(fileURLToPath(import.meta.url));
const { name, files } = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8'));

copyNotices(dir);
for (const ignore of strayGitignores(files)) rmSync(join(dir, ignore), { force: true });
const pack = spawnSync('npm', ['pack', '--dry-run', '--json'], { cwd: dir, encoding: 'utf8', shell: process.platform === 'win32' });
if (pack.status !== 0) throw new Error(`npm pack failed (exit ${pack.status}): ${pack.stderr || pack.error}`);
const packed = JSON.parse(pack.stdout)[0].files.map((f) => f.path);
const absent = new Set([...missingFiles(files, (f) => existsSync(join(dir, f))), ...missingFromPack(files, packed)]);
if (absent.size) throw new Error(`${name} would ship without: ${[...absent].join(', ')}`);
console.log(`${name}: ${packed.length} files, every one package.json names`);
