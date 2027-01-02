// BuilderForce's own source files, kept as files under app/overlay and copied into the upstream checkout.
import { cpSync, readdirSync, readFileSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const OVERLAY = resolve(fileURLToPath(new URL('../overlay', import.meta.url)));
const GUARD = 'src/vs/platform/networkGuard/electron-main/sessionGuard.ts';

export function applyOverlay(root) {
  cpSync(OVERLAY, root, { recursive: true });
}

/**
 * Electron keeps one onBeforeRequest listener for each session, so a direct call anywhere removes the network guard
 * from that session. Fails the build when upstream adds one; route it through guardSession in the patch.
 */
export function assertSessionsGuarded(root) {
  const unguarded = readdirSync(join(root, 'src'), { recursive: true, withFileTypes: true })
    .filter(entry => entry.isFile() && entry.name.endsWith('.ts') && !entry.name.endsWith('.test.ts'))
    .map(entry => join(entry.parentPath, entry.name))
    .filter(file => /\.onBeforeRequest\(/.test(readFileSync(file, 'utf8')))
    .map(file => relative(root, file).replaceAll('\\', '/'))
    .filter(file => file !== GUARD);
  if (unguarded.length) throw new Error(`These files replace the network guard of a session: ${unguarded.join(', ')}`);
}
