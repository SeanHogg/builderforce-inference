/**
 * The record of refused connections: one JSON object per line in the user data folder, on this computer only.
 * It holds the host and never the address, so paths and queries are not written down.
 */

/** Names under the user data folder. */
export const POLICY_FILE = 'network-guard.json';
export const BLOCKED_FILE = 'network-guard-blocked.jsonl';

/**
 * - `page`: a page the person or an agent opened in the browser.
 * - `subresource`: something a page in the browser asked for.
 * - `app`: the editor, an extension or a view.
 */
export type BlockedSource = 'page' | 'subresource' | 'app';

export interface BlockedConnection {
	readonly at: number;
	readonly host: string;
	readonly source: BlockedSource;
}

/** The records in `text`, oldest first. A line that is not a record (one still being written) is skipped. */
export function parseBlockedLog(text: string): BlockedConnection[] {
	const records: BlockedConnection[] = [];
	for (const line of text.split('\n')) {
		if (!line) {
			continue;
		}
		try {
			const { at, host, source } = JSON.parse(line) as BlockedConnection;
			if (typeof at === 'number' && typeof host === 'string' && (source === 'page' || source === 'subresource' || source === 'app')) {
				records.push({ at, host, source });
			}
		} catch {
			// Another process may still be writing this line.
		}
	}
	return records;
}

export interface BlockedHost {
	readonly host: string;
	readonly count: number;
	readonly lastAt: number;
}

/** One row for each host, the most recent first. */
export function summarizeBlocked(records: readonly BlockedConnection[]): BlockedHost[] {
	const hosts = new Map<string, BlockedHost>();
	for (const { host, at } of records) {
		const seen = hosts.get(host);
		hosts.set(host, { host, count: (seen?.count ?? 0) + 1, lastAt: Math.max(seen?.lastAt ?? 0, at) });
	}
	return [...hosts.values()].sort((a, b) => b.lastAt - a.lastAt);
}
