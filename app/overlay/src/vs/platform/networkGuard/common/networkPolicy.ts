/**
 * The network policy of BuilderForce Desktop: which hosts the app may talk to.
 *
 * Pure rules, no storage and no host API. Every enforcement point (Chromium sessions, Node sockets,
 * the shared process) asks the same two questions here: `isHostAllowed` and `isUrlAllowed`.
 *
 * This computer (loopback) is always reachable: local models, training and dev servers run there.
 * Anything the rules cannot read is refused.
 */

/**
 * - `approved`: this computer and the approved hosts.
 * - `local`: this computer only.
 * - `open`: no restriction.
 */
export type NetworkAccess = 'approved' | 'local' | 'open';

export const NETWORK_ACCESS_VALUES: readonly NetworkAccess[] = ['approved', 'local', 'open'];

export const NetworkGuardSetting = {
	Access: 'security.network.access',
	ApprovedHosts: 'security.network.approvedHosts',
	/** The BuilderForce extension's setting. Its `local-only` value also locks the shell. */
	InferenceMode: 'builderforce.inferenceMode',
} as const;

/** BuilderForce itself. The extension decides separately what may be sent to it. */
export const FIRST_PARTY_HOSTS: readonly string[] = ['builderforce.ai', '*.builderforce.ai'];

export interface NetworkPolicy {
	readonly access: NetworkAccess;
	readonly approvedHosts: readonly string[];
	/** Local only is on in BuilderForce, so the person's own approvals are suspended. */
	readonly suspended: boolean;
}

/** Used until a policy is known, and whenever it cannot be read. */
export const CLOSED_POLICY: NetworkPolicy = { access: 'local', approvedHosts: [], suspended: false };

const isAccess = (value: unknown): value is NetworkAccess => NETWORK_ACCESS_VALUES.includes(value as NetworkAccess);
const stringsOf = (value: unknown): string[] => Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : [];

/** The policy the person's settings describe. An unknown access value is treated as the default. */
export function resolveNetworkPolicy(settings: { access: unknown; approvedHosts: unknown; inferenceMode: unknown }): NetworkPolicy {
	const access = isAccess(settings.access) ? settings.access : 'approved';
	const approvedHosts = Array.isArray(settings.approvedHosts) ? stringsOf(settings.approvedHosts) : FIRST_PARTY_HOSTS;
	if (settings.inferenceMode === 'local-only' && access !== 'local') {
		// Sign-in is the way out of Local only, so BuilderForce stays reachable; the extension refuses everything else it would send.
		return { access: 'approved', approvedHosts: FIRST_PARTY_HOSTS, suspended: true };
	}
	return { access, approvedHosts, suspended: false };
}

/** Reads a serialized policy. Throws on anything that is not one. */
export function parseNetworkPolicy(text: string): NetworkPolicy {
	const value: unknown = JSON.parse(text);
	const { access, approvedHosts, suspended } = (value ?? {}) as Record<string, unknown>;
	if (!isAccess(access) || !Array.isArray(approvedHosts)) {
		throw new Error('Not a network policy');
	}
	return { access, approvedHosts: stringsOf(approvedHosts), suspended: suspended === true };
}

/** The one spelling of a host (lower case, punycode, decimal IPv4, bracketed IPv6), or undefined when it is not a bare host. */
export function canonicalHost(host: string): string | undefined {
	const bare = host.trim().replace(/%.*$/, '');
	const literal = bare.includes(':') && !bare.startsWith('[') ? `[${bare}]` : bare;
	if (!literal || /[/?#\\@\s]/.test(literal)) {
		return undefined;
	}
	try {
		const url = new URL(`http://${literal}/`);
		// A port means this was not a bare host.
		return url.port ? undefined : url.hostname.replace(/\.$/, '') || undefined;
	} catch {
		return undefined;
	}
}

const LOOPBACK = /^(?:localhost|127\.\d+\.\d+\.\d+|\[::1\]|\[::ffff:7f[0-9a-f]{2}:[0-9a-f]{1,4}\])$/;

export function isLoopbackHost(host: string): boolean {
	const canonical = canonicalHost(host);
	return canonical !== undefined && LOOPBACK.test(canonical);
}

/** An approved-hosts entry in its one spelling: `host` or `*.host`. A pasted address gives its host. Undefined when it names no host. */
export function normalizeHostPattern(entry: string): string | undefined {
	let value = entry.trim();
	if (value.includes('://')) {
		try {
			value = new URL(value).hostname;
		} catch {
			return undefined;
		}
	}
	const wildcard = value.startsWith('*.');
	const host = canonicalHost(wildcard ? value.slice(2) : value);
	if (!host || host.includes('*')) {
		return undefined;
	}
	return wildcard ? `*.${host}` : host;
}

/** `host` approves itself; `*.host` approves the host and its subdomains. */
function matches(host: string, entry: string): boolean {
	const pattern = normalizeHostPattern(entry);
	if (!pattern) {
		return false;
	}
	if (!pattern.startsWith('*.')) {
		return host === pattern;
	}
	return host === pattern.slice(2) || host.endsWith(pattern.slice(1));
}

export function isHostAllowed(policy: NetworkPolicy, host: string): boolean {
	if (policy.access === 'open') {
		return true;
	}
	const canonical = canonicalHost(host);
	if (!canonical) {
		return false;
	}
	return LOOPBACK.test(canonical)
		|| (policy.access === 'approved' && policy.approvedHosts.some(entry => matches(canonical, entry)));
}

const NETWORK_PROTOCOLS = new Set(['http:', 'https:', 'ws:', 'wss:', 'ftp:']);

/** The host a URL reaches over the network, null for the app's own schemes, undefined when it cannot be read. */
export function networkHostOf(url: string): string | null | undefined {
	try {
		const parsed = new URL(url);
		return NETWORK_PROTOCOLS.has(parsed.protocol) ? parsed.hostname : null;
	} catch {
		return undefined;
	}
}

export function isUrlAllowed(policy: NetworkPolicy, url: string): boolean {
	const host = networkHostOf(url);
	if (host === null || policy.access === 'open') {
		return true;
	}
	return host !== undefined && isHostAllowed(policy, host);
}
