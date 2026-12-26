// What bench/embed-retrieval.mjs asks of its set and of the ranks its search wrote. Pure: no files,
// no processes.
//
// Limits, fixed before the first run: against llama.cpp's vectors, bfi's find the answer first,
// and among the first ten, for a number of questions at most 3 of 300 apart, and MRR@10 is at
// most 0.01 apart; by meaning alone and together with the keyword search.
export const CHUNKS = 1172;
export const QUERIES = 300;
export const QUESTIONS_APART = 3;
export const MRR_APART = 0.01;

/** The last rank the search reports; 0 is an answer that is not among them. */
const DEEPEST = 10;
/** Every 1/rank is a whole number of these (the least common multiple of 1..10), so that an MRR
 *  exactly MRR_APART away is not put over it by rounding. */
const UNIT = 2520;

const BY_MEANING = ['bfi', 'llama.cpp'].flatMap((engine) => ['instruction', 'plain'].map((how) => `${engine}, ${how}`));
/** Every list of ranks the search has to write. */
export const LISTS = ['keyword', ...BY_MEANING, ...BY_MEANING.map((name) => `${name} + keyword`)];

/** What is wrong with the quality test's set, with what was found. */
export function setFailures(set) {
  return [['chunks', CHUNKS], ['queries', QUERIES]].flatMap(([key, wanted]) => {
    const list = set?.[key];
    const found = Array.isArray(list) ? list.length : 'no list of';
    return found === wanted ? [] : [`${found} ${key}, not ${wanted}`];
  });
}

const shown = (x) => (typeof x === 'number' || x === undefined ? String(x) : JSON.stringify(x));

/** Why `list` is not one rank per question, or null. */
function malformed(list) {
  if (list === undefined) return 'absent';
  if (!Array.isArray(list)) return `not a list but ${shown(list)}`;
  if (list.length !== QUERIES) return `${list.length} ranks, not ${QUERIES}`;
  const at = list.findIndex((x) => !(Number.isInteger(x) && x >= 0 && x <= DEEPEST));
  return at < 0 ? null : `rank ${at} is ${shown(list[at])}, not an integer from 0 to ${DEEPEST}`;
}

function measures(list) {
  const score = list.reduce((sum, x) => sum + (x > 0 ? UNIT / x : 0), 0);
  return { first: list.filter((x) => x === 1).length, ten: list.filter((x) => x > 0).length, score, mrr: score / (UNIT * QUERIES) };
}

/** Where bfi's measures `b` are further from llama.cpp's `l` than the limits allow. */
function apart(b, l) {
  const found = [];
  for (const [key, label] of [['first', 'first'], ['ten', 'first ten']]) {
    if (Math.abs(b[key] - l[key]) > QUESTIONS_APART) found.push(`${label} ${b[key]} vs ${l[key]} (at most ${QUESTIONS_APART} apart)`);
  }
  if (Math.abs(b.score - l.score) > Math.round(MRR_APART * UNIT * QUERIES)) found.push(`MRR@10 ${b.mrr.toFixed(6)} vs ${l.mrr.toFixed(6)} (at most ${MRR_APART} apart)`);
  return found;
}

/** `{ measured, failures }`: the measures of every well-formed list by its name, and all that
 *  fails, with the observed values. */
export function judge(ranks) {
  const measured = {};
  const failures = [];
  for (const name of LISTS) {
    const wrong = malformed(ranks?.[name]);
    if (wrong) failures.push(`${name}: ${wrong}`);
    else measured[name] = measures(ranks[name]);
  }
  for (const name of LISTS.filter((n) => n.startsWith('bfi'))) {
    const other = name.replace('bfi', 'llama.cpp');
    if (!measured[name] || !measured[other]) continue;
    const found = apart(measured[name], measured[other]);
    if (found.length) failures.push(`${name} against ${other}: ${found.join(', ')}`);
  }
  return { measured, failures };
}
