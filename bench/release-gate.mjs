#!/usr/bin/env node
// Matched-performance release gate over one engines-bench results.json (bench/engines-bench.mjs).
// The criterion is written down in docs/bench/release-gate.md; this script is its only implementation.
//
// X (candidate) regresses against Y (baseline) on a model only when the matched evidence supports it:
// one job and one runner (a single results.json with one threads/pp/tg and the SHA256-pinned model
// files), both engines measured in the same interleaved rounds, at least MIN_SAMPLES clean samples a
// side, a median drop STRICTLY over the threshold (5%: exactly 5% is not a regression) and a
// repeatable drop — either separated ranges (the candidate's best sample is below the baseline's
// worst) or every paired round (candidate and baseline of the same interleaved round) strictly
// slower. The paired rule keeps one anomalously good run from hiding a consistent drop; rounds that
// disagree are genuinely inconclusive. Both decode (tg128_lb when both sides have it — like-for-like,
// no sampling — else tg128) and prompt processing (pp512) are gated, with the same bar.
//
// Statuses: a median drop over the threshold without repeatability is 'noisy'; too few clean samples
// — every candidate run failing included — is 'insufficient'; broken or mismatched evidence is
// 'invalid'; identical A/B revisions is 'no-baseline'. None of those is a regression, and each is
// reported as itself. Exit codes: 0 pass / no-baseline / noisy, 1 regression, 2 invalid,
// 3 insufficient. Anything but pass, no-baseline and noisy fails closed.
//
// Usage:
//   node bench/release-gate.mjs --results bench-out/results.json --x bfi_b --y bfi_a [--out bench-out] [--threshold 0.05] [--min-samples 3]
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

export const DEFAULT_THRESHOLD = 0.05; // a median drop must be strictly over this
export const DEFAULT_MIN_SAMPLES = 3; // clean samples a side, the floor engines-bench verdicts use
export const EXIT = { pass: 0, 'no-baseline': 0, noisy: 0, regression: 1, invalid: 2, insufficient: 3 };
const ORDER = ['pass', 'insufficient', 'noisy', 'regression']; // a cell's severity, low to high

export function parseArgs(argv) {
  const o = { results: null, x: null, y: null, out: null, threshold: DEFAULT_THRESHOLD, minSamples: null };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i];
    if (!k.startsWith('--')) throw new Error(`unexpected argument ${k}`);
    const key = k.slice(2);
    const v = argv[++i];
    if (v === undefined) throw new Error(`missing value for ${k}`);
    if (key === 'threshold') o.threshold = Number(v);
    else if (key === 'min-samples') o.minSamples = Number(v);
    else if (key in o) o[key] = v;
    else throw new Error(`unknown option ${k}`);
  }
  if (!o.results || !o.x || !o.y) throw new Error('need --results, --x and --y');
  if (!(o.threshold >= 0 && o.threshold < 1)) throw new Error(`--threshold must be in [0, 1), got ${o.threshold}`);
  return o;
}

const bad = (reason) => ({ status: 'invalid', reason, cells: [] });

/// One cell: X's and Y's stats (`{ n, median, min, max }`) of one model and metric, plus `pairs`:
/// the clean samples of rounds BOTH sides measured. The bar is a median drop strictly over
/// `threshold` AND repeatable — ranges that do not touch (X's best below Y's worst) or every paired
/// round strictly slower; the rounds are interleaved, so a pair shares the machine's moment.
export function cellGate(xs, ys, { threshold = DEFAULT_THRESHOLD, minSamples = DEFAULT_MIN_SAMPLES, pairs = [] } = {}) {
  if (!xs || !ys) return { status: 'invalid', reason: 'a side has no cell' };
  if (xs.n < minSamples || ys.n < minSamples) return { status: 'insufficient', reason: `${xs.n} vs ${ys.n} clean samples, fewer than ${minSamples}` };
  if (![xs.median, ys.median, xs.min, xs.max, ys.min, ys.max].every(Number.isFinite) || xs.median <= 0 || ys.median <= 0)
    return { status: 'invalid', reason: `a non-finite or non-positive median (${xs.median} vs ${ys.median})` };
  const drop = (ys.median - xs.median) / ys.median;
  const separated = xs.max < ys.min;
  const paired = pairs.length >= minSamples && pairs.every((p) => p.x < p.y);
  const repeat = separated ? (paired ? 'ranges+rounds' : 'ranges') : paired ? 'rounds' : null;
  const base = { drop, separated, paired, pairs, x: xs, y: ys };
  if (drop > threshold && repeat) return { status: 'regression', reason: `median ${pct(drop)} slower, repeatable by ${repeat}`, ...base };
  if (drop > threshold) return { status: 'noisy', reason: `median ${pct(drop)} slower but the rounds disagree`, ...base };
  return { status: 'pass', reason: `median ${pct(drop)}`, ...base };
}

const pct = (d) => `${d >= 0 ? '-' : '+'}${(100 * Math.abs(d)).toFixed(2)}%`;

/// The rounds `samples` cover for one (model, engine), failed and excluded runs counted: they were
/// measured in those rounds. Null when a sample carries no round number.
function roundsOf(samples, model, engine) {
  const rounds = new Set();
  for (const s of samples.filter((r) => r.model === model && r.engine === engine)) {
    if (!Number.isInteger(s.round)) return null;
    rounds.add(s.round);
  }
  return rounds;
}

/// A sample's clean value for `metric`, or null: failed and other-load-excluded runs are out, and
/// a short run's tg128 is out (its pp and tg128_lb still count, as buildReport counts them).
function cleanValue(r, metric) {
  if (r.failed || r.flagged_loaded) return null;
  if (metric === 'tg128' && r.short_tg) return null;
  const v = metric === 'pp512' ? r.pp : metric === 'tg128_lb' ? (r.tg_lb ?? r.tg) : r.tg;
  return Number.isFinite(v) ? v : null;
}

/// `{ round, x, y }` for every round where BOTH engines have a clean sample of `metric`.
export function pairRounds(samples, model, x, y, metric) {
  const at = (engine) => new Map(samples.filter((r) => r.model === model && r.engine === engine).map((r) => [r.round, cleanValue(r, metric)]));
  const [mx, my] = [at(x), at(y)];
  const pairs = [];
  for (const [round, xv] of mx) {
    const yv = my.get(round);
    if (Number.isFinite(xv) && Number.isFinite(yv)) pairs.push({ round, x: xv, y: yv });
  }
  return pairs.sort((a, b) => a.round - b.round);
}

/// The gate over a whole report: `{ status, reason, cells }` with one cell per (model, metric),
/// decode and pp512. Statuses by severity: 'invalid' (the evidence is broken: nothing can be
/// claimed), 'regression' (a cell proven), 'noisy', 'insufficient', 'pass'; 'no-baseline' when X
/// and Y are the same revision.
export function evaluateGate(report, x, y, { threshold = DEFAULT_THRESHOLD, minSamples = null } = {}) {
  if (!report || typeof report !== 'object') return bad('no report');
  const { meta, models, engines, cells, samples } = report;
  if (!meta || typeof meta !== 'object') return bad('report.meta is missing');
  if (!Array.isArray(models) || !models.length) return bad('report.models is missing or empty');
  if (!Array.isArray(engines) || !cells || typeof cells !== 'object') return bad('report.engines or report.cells is missing');
  if (!Array.isArray(samples)) return bad('report.samples is missing: not an engines-bench results.json');
  if (x === y) return bad(`--x and --y are both ${x}`);
  if (!engines.includes(x) || !engines.includes(y)) return bad(`engines ${x} and ${y} are not both in the report (${engines})`);
  // One results.json is one job on one runner by construction; these prove the workloads match:
  // one thread count and token workload for the whole file, and the SHA256s of the model files.
  if (!Number.isFinite(meta.threads) || meta.threads <= 0) return bad('meta.threads is missing: the thread count is not recorded');
  if (!Number.isFinite(meta.pp) || !Number.isFinite(meta.tg)) return bad('meta.pp/meta.tg is missing: the token workload is not recorded');
  if (typeof meta.models_sha256 !== 'string' || !meta.models_sha256.trim()) return bad('meta.models_sha256 is missing: the model files are not pinned by hash');
  // X and Y are the same revision: there is no baseline to regress against (first release).
  if (meta[x] !== undefined && meta[x] === meta[y]) return { status: 'no-baseline', reason: `${x} and ${y} are the same revision (${meta[x]})`, cells: [] };
  const min = minSamples ?? (Number.isFinite(meta.min_samples) ? meta.min_samples : DEFAULT_MIN_SAMPLES);

  const out = [];
  for (const model of models) {
    const [rx, ry] = [roundsOf(samples, model, x), roundsOf(samples, model, y)];
    if (!rx || !ry || rx.size === 0 || rx.size !== ry.size || ![...rx].every((r) => ry.has(r)))
      return bad(`${model}: ${x} and ${y} were not measured in the same rounds (not one interleaved job)`);
    const [cx, cy] = [cells[model]?.[x], cells[model]?.[y]];
    if (!cx || !cy) return bad(`${model}: a side has no cell`);
    // Like-for-like decode when both sides have it (two bfi builds), else the engine-path tg128.
    const decode = cx.tg128_lb?.n && cy.tg128_lb?.n ? 'tg128_lb' : 'tg128';
    for (const metric of [decode, 'pp512'])
      out.push({ model, metric, ...cellGate(cx[metric], cy[metric], { threshold, minSamples: min, pairs: pairRounds(samples, model, x, y, metric) }) });
  }
  if (out.some((c) => c.status === 'invalid')) return { status: 'invalid', reason: out.find((c) => c.status === 'invalid').reason, cells: out };
  const worst = out.reduce((a, c) => (ORDER.indexOf(c.status) > ORDER.indexOf(a) ? c.status : a), 'pass');
  const reason = worst === 'pass' ? `no decode or pp drop over ${pct(threshold).slice(1)} in any model` : out.find((c) => c.status === worst).reason;
  return { status: worst, reason, cells: out };
}

const f2 = (v) => (Number.isFinite(v) ? v.toFixed(2) : 'n/a');

export function toMarkdown(g, x, y, threshold) {
  const L = [];
  L.push(`# Release gate: ${x} vs ${y} (generated)`, '');
  L.push(`**${g.status}** — ${g.reason}`, '');
  if (g.cells.length) {
    L.push('| Model | metric | n (X/Y) | Y median | X median | drop | repeatable | verdict |', '|---|---|---|---|---|---|---|---|');
    for (const c of g.cells) {
      const how = [c.separated ? 'ranges' : '', c.paired ? 'rounds' : ''].filter(Boolean).join('+') || 'no';
      L.push(`| ${c.model} | ${c.metric} | ${c.x?.n ?? 0}/${c.y?.n ?? 0} | ${f2(c.y?.median)} | ${f2(c.x?.median)} | ${Number.isFinite(c.drop) ? pct(c.drop) : 'n/a'} | ${how} | ${c.status} |`);
    }
    L.push('');
  }
  L.push(
    `Criterion (docs/bench/release-gate.md): a regression only when, per model and metric (decode and pp512), both sides have clean samples from the same interleaved rounds of one job, the median drop is strictly over ${(100 * threshold).toFixed(0)}% and the drop is repeatable (X max < Y min, or every paired round strictly slower). ` +
      'A drop over the threshold without repeatability is noisy, too few clean samples is insufficient (fails closed), broken evidence is invalid, identical revisions are no-baseline; none of those is a regression.',
    '',
  );
  return L.join('\n');
}

async function main() {
  const o = parseArgs(process.argv.slice(2));
  let report;
  try {
    report = JSON.parse(readFileSync(o.results, 'utf8'));
  } catch (e) {
    console.error(`::error::release gate cannot read ${o.results}: ${e.message}`);
    process.exit(EXIT.invalid);
  }
  const g = evaluateGate(report, o.x, o.y, { threshold: o.threshold, minSamples: o.minSamples });
  const md = toMarkdown(g, o.x, o.y, o.threshold);
  console.log(md);
  if (o.out) {
    mkdirSync(o.out, { recursive: true });
    writeFileSync(join(o.out, 'gate.json'), JSON.stringify({ x: o.x, y: o.y, threshold: o.threshold, ...g }, null, 2));
    writeFileSync(join(o.out, 'gate.md'), md);
  }
  if (EXIT[g.status] !== 0) console.error(`::error::release gate ${g.status}: ${g.reason}`);
  else if (g.status !== 'pass') console.error(`::warning::release gate ${g.status}: ${g.reason}`);
  process.exit(EXIT[g.status]);
}

if (import.meta.url === `file://${process.argv[1]}` || process.argv[1]?.endsWith('release-gate.mjs')) {
  main().catch((e) => {
    console.error(`::error::${e.message}`);
    process.exit(EXIT.invalid);
  });
}
