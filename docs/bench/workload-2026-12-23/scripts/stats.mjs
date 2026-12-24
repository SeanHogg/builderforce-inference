// The shared statistics of the workload benchmark scripts (stats-agent.mjs, stats-spec.mjs).

/** The median of `a` (the mean of the two middle values for an even count); NaN for an empty list. */
export const med = a => { const s = [...a].sort((x, y) => x - y); const n = s.length; return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : NaN; };
