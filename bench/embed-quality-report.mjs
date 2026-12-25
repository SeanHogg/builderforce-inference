// Recall and MRR of each way to search, with 95% intervals over the questions (embed-quality.mjs).
const TOP = 10;
const RESAMPLES = 5000;

/** What one question gives by the rank of its answer (0: not among the first ten). */
export const METRICS = {
  'recall@1': (rank) => Number(rank === 1),
  'recall@10': (rank) => Number(rank > 0),
  'MRR@10': (rank) => (rank > 0 ? 1 / rank : 0),
};

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

/** A small generator with a fixed seed (mulberry32), so that the report can be made again. */
function random(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}

/** The 95% bootstrap interval of the mean of `values`. */
export function interval(values) {
  const next = random(1);
  const means = Array.from({ length: RESAMPLES }, () => mean(values.map(() => values[Math.floor(next() * values.length)])));
  means.sort((a, b) => a - b);
  return [means[Math.floor(RESAMPLES * 0.025)], means[Math.ceil(RESAMPLES * 0.975) - 1]];
}

/** What a random order of `n` chunks gives. */
export const chance = (n) => ({ 'recall@1': 1 / n, 'recall@10': TOP / n, 'MRR@10': Array.from({ length: TOP }, (_, i) => 1 / (i + 1)).reduce((a, b) => a + b) / n });

const three = (x) => x.toFixed(3);
const signed = (x) => (x < 0 ? '' : '+') + x.toFixed(3);

/** The table for the questions in `picked` (their numbers). */
function table(ranks, picked, chunkCount) {
  const names = Object.keys(METRICS);
  const row = (method, cells) => `| ${method} | ${cells.join(' | ')} |`;
  const rows = Object.entries(ranks).map(([method, all]) => {
    const list = picked.map((i) => all[i]);
    const cells = names.map((m) => {
      const values = list.map(METRICS[m]);
      return `${three(mean(values))} (${interval(values).map(three).join('-')})`;
    });
    const difference = picked.map((i) => METRICS['MRR@10'](all[i]) - METRICS['MRR@10'](ranks.keyword[i]));
    return row(method, [...cells, method === 'keyword' ? '-' : `${signed(mean(difference))} (${interval(difference).map(signed).join(' to ')})`]);
  });
  return [
    row('search by', [...names, 'MRR@10 less that of keyword']),
    `|---|${[...names, ''].map(() => '---').join('|')}|`,
    row('chance', [...names.map((m) => three(chance(chunkCount)[m])), '-']),
    ...rows,
  ];
}

/** `ranks`: `{ method: [rank per query] }`, with `keyword` among them. A Markdown report: all questions, then each language's; always among all chunks. */
export function report({ queries, chunks }, ranks) {
  const langs = [...new Set(queries.map((q) => q.path.split('/')[0]))];
  const all = queries.map((_, i) => i);
  const groups = [['All', all], ...langs.map((lang) => [`Only ${lang}`, all.filter((i) => queries[i].path.startsWith(`${lang}/`))])];
  return [
    `${chunks.length} chunks. A question is the first sentence of a function's doc comment; the answer is the chunk with the function; all comment lines were taken out of the code. In brackets: 95% bootstrap interval over the questions.`,
    ...groups.flatMap(([name, picked]) => ['', `${name}: ${picked.length} questions`, '', ...table(ranks, picked, chunks.length)]),
  ].join('\n');
}
