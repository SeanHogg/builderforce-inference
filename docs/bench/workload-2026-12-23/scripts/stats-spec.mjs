// Medians over rounds for the speculative-decoding benchmark.
// usage: node stats-spec.mjs <results dir>
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const dir = process.argv[2];
const med = a => { const s = [...a].sort((x, y) => x - y); const n = s.length; return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : NaN; };
const r2 = x => Math.round(x * 100) / 100;
const series = {};
const push = (k, v) => (series[k] ??= []).push(v);

for (const f of readdirSync(dir).sort()) {
  if (/^bfi-r\d+\.md$/.test(f)) {
    const t = readFileSync(join(dir, f), 'utf8');
    const plain = t.match(/decode x\d+ \(plain\) \| ([\d.]+)/);
    const fast = t.match(/decode x\d+ \(draft-model k=\d+\) \| ([\d.]+)/);
    const acc = t.match(/acceptance ([\d.]+)% \((\d+)\/(\d+)/);
    const same = t.match(/greedy output (\w+)/);
    if (plain) push('bfi-plain', +plain[1]);
    if (fast) push('bfi-draft', +fast[1]);
    if (plain && fast) push('bfi-speedup', +fast[1] / +plain[1]);
    if (acc) push('bfi-acceptance', +acc[1]);
    if (same) push('bfi-greedy', same[1]);
  }
  const j = f.match(/^((llamacpp|ik)-(plain|draft))\.jsonl$/);
  if (j) {
    for (const l of readFileSync(join(dir, f), 'utf8').split(/\r?\n/).filter(Boolean)) {
      const o = JSON.parse(l);
      if (!o.summary) continue;
      if (j[3] === 'draft' && !(o.drafted > 0)) continue; // speculation did not run
      push(j[1], o.tps);
      if (j[3] === 'draft') push(`${j[2]}-acceptance`, (100 * o.accepted) / o.drafted);
    }
  }
}
for (const [k, v] of Object.entries(series)) {
  const nums = v.every(x => typeof x === 'number');
  console.log(JSON.stringify({ series: k, values: nums ? v.map(r2) : v, median: nums ? r2(med(v)) : undefined }));
}
