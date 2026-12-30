#!/usr/bin/env node
// Fails unless the bundled `bfi` CLI (with LICENSE, THIRD_PARTY_NOTICES and NOTICE.md) is at `<appRoot>/bfi/`, both in
// the packaged app (where it is also run: `bfi --version`) and inside the installer made from it
// (.deb listed with dpkg-deb; .dmg mounted read-only; the Windows setup .exe installed silently into a
// scratch folder, as there is no Inno listing tool on the runner).
//   node app/scripts/check-bundle.mjs --platform <p> --arch <a> --version <v>
import { assertDesktopProduct } from './branding.mjs';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { appRootPath, BFI_DIR, bfiBinaryName, installerName, missingBfiFiles, PRODUCT_NAME } from './lib.mjs';

const APP = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const BUILD = resolve(process.env.SYNAPSE_BUILD_DIR || join(APP, '.build'));
const OUT = join(BUILD, 'out');

const fail = (msg) => { console.error(`::error::check-bundle: ${msg}`); process.exit(1); };

function parseArgs(argv) {
  const opts = {};
  for (let i = 0; i < argv.length; i += 2) opts[argv[i].replace(/^--/, '')] = argv[i + 1];
  for (const k of ['platform', 'arch', 'version']) if (!opts[k]) fail(`missing --${k}`);
  return opts;
}

/** App-root-relative paths of every file under `<appRoot>/bfi`. */
function listBfiDir(appRoot) {
  const dir = join(appRoot, BFI_DIR);
  if (!existsSync(dir)) return [];
  return readdirSync(dir, { recursive: true, withFileTypes: true })
    .filter((e) => e.isFile())
    .map((e) => relative(appRoot, join(e.parentPath ?? e.path, e.name)));
}

function requireBundle(where, platform, present) {
  const missing = missingBfiFiles(platform, present);
  if (missing.length) fail(`${where} is missing ${missing.join(', ')}`);
  console.log(`${where}: bundled bfi present`);
}

function checkPackaged({ platform, arch }) {
  const appRoot = join(BUILD, ...appRootPath(platform, arch));
  requireBundle(`packaged app (${appRoot})`, platform, listBfiDir(appRoot));
  assertDesktopProduct(JSON.parse(readFileSync(join(appRoot, 'product.json'), 'utf8')));
  const binary = join(appRoot, BFI_DIR, bfiBinaryName(platform));
  const r = spawnSync(binary, ['--version'], { encoding: 'utf8' });
  if (r.status !== 0) fail(`${binary} --version failed (exit ${r.status ?? r.error?.message}): ${r.stderr}`);
  console.log(`bundled ${r.stdout.trim()}`);
}

function checkDeb(deb, platform) {
  const r = spawnSync('dpkg-deb', ['-c', deb], { encoding: 'utf8', maxBuffer: 1 << 28 });
  if (r.status !== 0) fail(`dpkg-deb -c ${deb} failed: ${r.stderr}`);
  const marker = '/resources/app/';
  const present = r.stdout.split('\n')
    .map((line) => line.split(/\s+/).slice(5).join(' '))
    .filter((p) => p.includes(marker))
    .map((p) => p.slice(p.indexOf(marker) + marker.length));
  requireBundle(deb, platform, present);
}

function checkDmg(dmg, platform) {
  const mount = mkdtempSync(join(tmpdir(), 'synapse-dmg-'));
  const attach = spawnSync('hdiutil', ['attach', '-nobrowse', '-readonly', '-mountpoint', mount, dmg], { encoding: 'utf8' });
  if (attach.status !== 0) fail(`hdiutil attach ${dmg} failed: ${attach.stderr}`);
  let present;
  try {
    present = listBfiDir(join(mount, `${PRODUCT_NAME}.app`, 'Contents', 'Resources', 'app'));
  } finally {
    spawnSync('hdiutil', ['detach', mount, '-force'], { stdio: 'inherit' });
    rmSync(mount, { recursive: true, force: true });
  }
  requireBundle(dmg, platform, present); // after the detach: a failure exits the process
}

/**
 * The Inno setup has no listing tool on the runner, so it is installed: silently, per user, into a
 * scratch folder, without launching the app afterwards. The runner is thrown away after the job.
 */
function checkSetup(setup, platform) {
  // Windows TEMP can use an 8.3 alias (RUNNER~1). WScript resolves the link to the long name.
  const dir = realpathSync.native(mkdtempSync(join(tmpdir(), 'synapse-setup-')));
  const args = ['/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/SP-', '/CURRENTUSER', `/DIR=${dir}`, '/MERGETASKS=!runcode'];
  const r = spawnSync(setup, args, { stdio: 'inherit', timeout: 15 * 60_000 });
  if (r.status !== 0) fail(`${setup} ${args.join(' ')} failed (exit ${r.status ?? r.error?.message})`);
  // `{app}\resources\app`, or one level down if the installer lays the app out in a versioned folder.
  const roots = [join(dir, 'resources', 'app'), ...readdirSync(dir).map((d) => join(dir, d, 'resources', 'app'))];
  const appRoot = roots.find((p) => existsSync(p));
  if (!appRoot) fail(`${setup} installed no resources/app under ${dir}`);
  requireBundle(`${setup} (installed at ${appRoot})`, platform, listBfiDir(appRoot));
  const check = spawnSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-File',
    join(APP, 'scripts', 'check-shortcut.ps1'), '-InstallDir', dir], { stdio: 'inherit' });
  if (check.status !== 0) fail(`Windows setup did not create a working ${PRODUCT_NAME} desktop shortcut`);
}

function main() {
  const ctx = parseArgs(process.argv.slice(2));
  checkPackaged(ctx);
  if (ctx.platform === 'win32') checkSetup(join(OUT, installerName(ctx.version, 'win32', ctx.arch, 'setup')), ctx.platform);
  if (ctx.platform === 'linux') checkDeb(join(OUT, installerName(ctx.version, 'linux', ctx.arch, 'deb')), ctx.platform);
  if (ctx.platform === 'darwin') checkDmg(join(OUT, installerName(ctx.version, 'darwin', ctx.arch, 'dmg')), ctx.platform);
}

main();
