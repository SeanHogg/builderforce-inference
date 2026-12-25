// A search test whose answers nobody picked: a function's doc comment is the question, and the
// chunk that holds the function is the answer. Every comment line is taken out of the code first.
import { createHash } from 'node:crypto';

const RUST_FN = /^\s*(?:pub(?:\([^)]*\))?\s+)?(?:(?:const|async|unsafe|extern\s+"C")\s+)*fn\s+(\w+)/;
const TS_FN = /^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*(\w+)/;
const TS_METHOD = /^\s*(?:(?:public|private|protected|static|async|override|abstract|get|set)\s+)*(\w+)\s*(?:<[^>]*>)?\(/;
const NO_NAME = new Set(['constructor', 'if', 'for', 'while', 'switch', 'return', 'catch', 'super', 'function']);
const WORDS = { least: 5, most: 40 };

/** The first sentence of a doc comment's lines, as plain words. */
export function firstSentence(lines) {
  const end = lines.findIndex((l, i) => i > 0 && (l === '' || l.startsWith('@')));
  const text = (end < 0 ? lines : lines.slice(0, end)).filter((l) => l && !l.startsWith('@')).join(' ');
  const plain = text.replace(/\{@\w+\s+([^}]*)\}/g, '$1').replace(/\[([^\]]*)\]\([^)]*\)/g, '$1').replace(/[`[\]*]/g, '');
  const stop = plain.search(/(?<!\be\.g|\bi\.e|\betc)[.!?](?=\s|$)/);
  return (stop < 0 ? plain : plain.slice(0, stop)).replace(/\s+/g, ' ').trim();
}

/** `source` without its comment lines, and `{ query, name, line }` per documented function; `line` counts in the result. */
export function split(source, rust) {
  const kept = [];
  const found = [];
  let doc = [];
  let block = false;
  for (const line of source.replaceAll('\r\n', '\n').split('\n')) {
    const text = line.trim();
    if (block || text.startsWith('/*')) {
      if (!block) doc = [];
      const isDoc = block === 'doc' || (!block && text.startsWith('/**') && !rust);
      if (isDoc) doc.push(text.replace(/^\/\*\*/, '').replace(/\*\/.*$/, '').replace(/^\*+/, '').trim());
      block = text.includes('*/') ? false : isDoc ? 'doc' : 'plain';
      if (!block && isDoc) while (doc[0] === '') doc.shift();
      continue;
    }
    if (text.startsWith('//')) {
      if (rust && /^\/\/\/(?!\/)/.test(text)) doc.push(text.slice(3).trim());
      else doc = [];
      continue;
    }
    kept.push(line);
    if (doc.length && /^(#\[|@\w)/.test(text)) continue;
    if (doc.length) {
      const name = (rust ? line.match(RUST_FN) : (line.match(TS_FN) ?? line.match(TS_METHOD)))?.[1];
      if (name && !NO_NAME.has(name)) found.push({ query: firstSentence(doc), name, line: kept.length });
    }
    doc = [];
  }
  return { text: kept.join('\n'), found };
}

/** Whether a question can be asked: enough words, and not the function's own name. */
export function usable({ query, name }) {
  const words = query.split(' ').length;
  return words >= WORDS.least && words <= WORDS.most && !query.toLowerCase().includes(name.toLowerCase());
}

const key = (text) => createHash('sha256').update(text).digest('hex');
/** `items` in an order that nobody chose and that is the same every time. */
export const shuffled = (items, text) => items.map((item) => [key(text(item)), item]).sort(([a], [b]) => (a < b ? -1 : 1)).map(([, item]) => item);

/** The questions whose answer is in a chunk; none that is asked of two functions. */
function answerable(found, chunks) {
  const asked = Map.groupBy(found, (q) => q.query.toLowerCase());
  const byPath = Map.groupBy(chunks, (c) => c.path);
  const held = (q) => byPath.get(q.path)?.some((c) => c.startLine <= q.line && q.line <= c.endLine);
  return found.filter((q) => usable(q) && asked.get(q.query.toLowerCase()).length === 1 && held(q));
}

/** Paths of whole files with a question each, in `shuffled` order, until they hold `least.chunks` chunks and `least.queries` questions. */
export function pickFiles(found, chunks, least) {
  const asked = Map.groupBy(answerable(found, chunks), (q) => q.path);
  const sizes = Map.groupBy(chunks, (c) => c.path);
  const picked = [];
  const held = { chunks: 0, queries: 0 };
  for (const path of shuffled([...asked.keys()], (p) => p)) {
    if (held.chunks >= least.chunks && held.queries >= least.queries) break;
    picked.push(path);
    held.chunks += sizes.get(path).length;
    held.queries += asked.get(path).length;
  }
  return picked;
}

/** Up to `count` of the questions that can be answered. */
export const pickQueries = (found, chunks, count) => shuffled(answerable(found, chunks), (q) => `${q.path}:${q.line}`).slice(0, count);
