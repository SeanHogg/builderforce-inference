/**
 * Enforces the network policy on everything Chromium loads: the workbench, webviews and the built-in browser.
 */
import { app, session, webContents } from 'electron';
import { writeFileSync } from 'fs';
import { join } from 'path';
import { BLOCKED_FILE, type BlockedSource } from '../common/blockedLog.js';
import { CLOSED_POLICY, isUrlAllowed, networkHostOf, type NetworkPolicy } from '../common/networkPolicy.js';
import { installNetworkGuard, NETWORK_GUARD_ENV, recordBlocked, writePolicy } from '../node/networkGuard.js';

type BeforeRequestListener = (details: Electron.OnBeforeRequestListenerDetails, callback: (response: Electron.CallbackResponse) => void) => void;

let policy: NetworkPolicy = CLOSED_POLICY;

function sourceOf(target: Electron.Session, details: Electron.OnBeforeRequestListenerDetails): BlockedSource {
	if (target === session.defaultSession) {
		return 'app';
	}
	return details.resourceType === 'mainFrame' ? 'page' : 'subresource';
}

/**
 * Puts the guard in front of `inner` on a session. Electron keeps ONE `onBeforeRequest` listener for each session, so
 * every caller that needs one must set it here: a direct `webRequest.onBeforeRequest` would remove the guard.
 */
export function guardSession(target: Electron.Session, inner: BeforeRequestListener | null): void {
	target.webRequest.onBeforeRequest((details, callback) => {
		if (!isUrlAllowed(policy, details.url)) {
			recordBlocked(networkHostOf(details.url) ?? '', sourceOf(target, details));
			callback({ cancel: true });
		} else if (inner) {
			inner(details, callback);
		} else {
			callback({ cancel: false });
		}
	});
}

/** WebRTC opens its own UDP sockets, which no request listener sees. Pages in the browser may use it only through the proxy path. */
function limitWebRtc(contents: Electron.WebContents): void {
	const closed = policy.access === 'local' || (policy.access === 'approved' && contents.session !== session.defaultSession);
	contents.setWebRTCIPHandlingPolicy(closed ? 'disable_non_proxied_udp' : 'default');
}

export interface PolicySource {
	read(): NetworkPolicy;
	/** Calls back when `read` may answer differently. */
	onDidChange(listener: () => void): void;
}

/** Starts the guard. Call it before the first window, session or utility process. */
export function startNetworkGuard(userDataPath: string, source: PolicySource): void {
	const apply = () => {
		policy = source.read();
		writePolicy(userDataPath, policy);
		webContents.getAllWebContents().forEach(limitWebRtc);
	};
	// The record covers one run of the app.
	writeFileSync(join(userDataPath, BLOCKED_FILE), '');
	apply();
	source.onDidChange(apply);
	process.env[NETWORK_GUARD_ENV] = userDataPath;
	installNetworkGuard(userDataPath);

	app.on('session-created', created => {
		guardSession(created, null);
		// Chromium fetches spelling dictionaries from Google.
		created.setSpellCheckerEnabled(false);
	});
	app.on('web-contents-created', (_event, contents) => limitWebRtc(contents));
}
