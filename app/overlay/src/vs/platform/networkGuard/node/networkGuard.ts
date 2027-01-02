/**
 * Enforces the network policy on the Node side of every editor process: the main process, the extension hosts,
 * the shared process and the other utility processes.
 *
 * `net.Socket.prototype.connect` is the one way out for http, https, tls, http2, WebSocket and Node's fetch, so the
 * check sits there and not in each client. The main process writes the policy file; each process re-reads it when it changes.
 *
 * Not covered: a program started as its own process (a terminal, git, a language server), and a worker thread.
 */
import * as dgram from 'dgram';
import * as fs from 'fs';
import * as net from 'net';
import { join } from 'path';
import { BLOCKED_FILE, type BlockedSource, POLICY_FILE } from '../common/blockedLog.js';
import { canonicalHost, CLOSED_POLICY, isHostAllowed, isUrlAllowed, networkHostOf, type NetworkPolicy, parseNetworkPolicy } from '../common/networkPolicy.js';

/** Carries the folder of the policy file from the main process to the processes it starts. */
export const NETWORK_GUARD_ENV = 'BUILDERFORCE_NETWORK_GUARD';

const MAX_LOG_BYTES = 256 * 1024;
const KEPT_LINES = 200;
/** A host that is retried in a loop is recorded once in this time. */
const REPEAT_MS = 5000;

interface GuardState {
	folder?: string;
	policy: NetworkPolicy;
	/** Identifies the version of the policy file that `policy` was read from. */
	stamp?: string;
	readonly recent: Map<string, number>;
}

/**
 * One state for the process. The bootstrap that installs the guard and the code that asks it later are separate
 * bundles, each with its own copy of this module, so a module variable would read as "not installed" in the second.
 */
const STATE = Symbol.for('builderforce.networkGuard');
const holder = globalThis as unknown as { [STATE]?: GuardState };
const state: GuardState = holder[STATE] ??= { policy: CLOSED_POLICY, recent: new Map() };

export function isNetworkGuardInstalled(): boolean {
	return state.folder !== undefined;
}

/** The policy in force. A missing or unreadable file closes the network; it is read again at the next call. */
export function currentPolicy(): NetworkPolicy {
	if (!state.folder) {
		return CLOSED_POLICY;
	}
	const file = join(state.folder, POLICY_FILE);
	try {
		const { mtimeMs, size, ino } = fs.statSync(file);
		const next = `${mtimeMs}:${size}:${ino}`;
		if (next !== state.stamp) {
			state.policy = parseNetworkPolicy(fs.readFileSync(file, 'utf8'));
			state.stamp = next;
		}
	} catch {
		state.policy = CLOSED_POLICY;
		state.stamp = undefined;
	}
	return state.policy;
}

/** Replaces the policy file in one step, so no process reads half of it. */
export function writePolicy(target: string, next: NetworkPolicy): void {
	const file = join(target, POLICY_FILE);
	const text = JSON.stringify(next);
	const temporary = `${file}.${process.pid}.tmp`;
	fs.writeFileSync(temporary, text);
	try {
		fs.renameSync(temporary, file);
	} catch {
		// Windows refuses the rename while another process has the file open.
		fs.writeFileSync(file, text);
		fs.rmSync(temporary, { force: true });
	}
}

export function recordBlocked(host: string, source: BlockedSource): void {
	const { folder, recent } = state;
	if (!folder) {
		return;
	}
	const at = Date.now();
	const key = `${source} ${host}`;
	if (at - (recent.get(key) ?? 0) < REPEAT_MS) {
		return;
	}
	if (recent.size > 500) {
		recent.clear();
	}
	recent.set(key, at);
	const file = join(folder, BLOCKED_FILE);
	try {
		fs.appendFileSync(file, JSON.stringify({ at, host, source }) + '\n');
		if (fs.statSync(file).size > MAX_LOG_BYTES) {
			fs.writeFileSync(file, fs.readFileSync(file, 'utf8').split('\n').slice(-KEPT_LINES).join('\n'));
		}
	} catch {
		// The connection stays refused when it cannot be recorded.
	}
}

export class NetworkBlockedError extends Error {
	readonly code = 'ERR_NETWORK_BLOCKED';
	constructor(host: string) {
		super(`BuilderForce Desktop blocked the connection to ${host}. Approve the host in the setting security.network.approvedHosts to allow it.`);
		this.name = 'NetworkBlockedError';
	}
}

/** The error for a refused host, which is then recorded, or undefined when it may be reached. */
function refusal(host: string): NetworkBlockedError | undefined {
	if (isHostAllowed(currentPolicy(), host)) {
		return undefined;
	}
	const name = canonicalHost(host) ?? host;
	recordBlocked(name, 'app');
	return new NetworkBlockedError(name);
}

/** The other computer a pipe path names (`\\server\pipe\x`), or undefined for a pipe on this one. */
function remotePipeHost(path: string): string | undefined {
	const server = process.platform === 'win32' ? /^[\\/]{2}([^\\/]+)/.exec(path)?.[1] : undefined;
	return server === '.' || server === '?' ? undefined : server;
}

/** The host that the arguments of `net.Socket.connect` name, or undefined for a local pipe. */
export function connectHost(args: readonly unknown[]): string | undefined {
	// `net.connect` passes its arguments on as one normalized array.
	const list: readonly unknown[] = Array.isArray(args[0]) ? args[0] : args;
	const first = list[0];
	if (first && typeof first === 'object') {
		const { path, host } = first as { path?: unknown; host?: unknown };
		return path ? remotePipeHost(String(path)) : String(host || 'localhost');
	}
	if (typeof first === 'string' && !/^\d+$/.test(first)) {
		return remotePipeHost(first);
	}
	return typeof list[1] === 'string' && list[1] ? list[1] : 'localhost';
}

type AnyFunction = (...args: unknown[]) => unknown;

function guardSockets(): void {
	const prototype = net.Socket.prototype as unknown as { connect: AnyFunction };
	const connect = prototype.connect;
	prototype.connect = function (this: net.Socket, ...args: unknown[]) {
		const host = connectHost(args);
		const error = host === undefined ? undefined : refusal(host);
		if (!error) {
			return connect.apply(this, args);
		}
		// Callers add their listeners, and tls finishes its setup, after connect returns.
		(this as unknown as { connecting: boolean }).connecting = true;
		process.nextTick(() => this.destroy(error));
		return this;
	};
}

function guardDatagrams(): void {
	const prototype = dgram.Socket.prototype as unknown as Record<'send' | 'connect', AnyFunction>;
	for (const method of ['send', 'connect'] as const) {
		const original = prototype[method];
		prototype[method] = function (this: dgram.Socket, ...args: unknown[]) {
			// The address is the only string after the first argument, which for `send` is the message.
			const address = args.slice(1).find(arg => typeof arg === 'string' && arg) as string | undefined;
			const error = address ? refusal(address) : undefined;
			if (!error) {
				return original.apply(this, args);
			}
			const callback = args[args.length - 1];
			if (typeof callback === 'function') {
				process.nextTick(callback as AnyFunction, error);
			}
			return undefined;
		};
	}
}

/** Checks the address itself as well as the socket: behind a proxy, the socket only names the proxy. */
function guardFetch(): void {
	const fetch = globalThis.fetch;
	globalThis.fetch = async (input, init) => {
		const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
		if (!isUrlAllowed(currentPolicy(), url)) {
			throw refusal(networkHostOf(url) ?? '') ?? new NetworkBlockedError(url);
		}
		return fetch(input, init);
	};
}

/** Installs the guard in this process. `target` is the user data folder; without one the guard is off. */
export function installNetworkGuard(target: string | undefined = process.env[NETWORK_GUARD_ENV]): void {
	if (state.folder || !target) {
		return;
	}
	state.folder = target;
	guardSockets();
	guardDatagrams();
	if (typeof globalThis.fetch === 'function') {
		guardFetch();
	}
}

type RawRequest = (options: any, callback?: (response: any) => void) => any;

/**
 * Guards Electron's `net.request` in a utility process, which opens no Node socket and passes no session listener.
 * Chromium follows redirects itself there, so each hop is checked too.
 */
export function guardRawRequest(raw: RawRequest): RawRequest {
	return (options, callback) => {
		if (!isNetworkGuardInstalled()) {
			return raw(options, callback);
		}
		const error = refusal(String(options.hostname ?? options.host ?? ''));
		if (error) {
			throw error;
		}
		const request = raw(options, callback);
		request.on('redirect', (_status: number, _method: string, url: string) => {
			if (!isUrlAllowed(currentPolicy(), url)) {
				const refused = refusal(networkHostOf(url) ?? '') ?? new NetworkBlockedError(url);
				request.abort();
				request.emit('error', refused);
			}
		});
		return request;
	};
}
