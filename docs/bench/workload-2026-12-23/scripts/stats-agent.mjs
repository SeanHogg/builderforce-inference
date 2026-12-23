// Medians over rounds for the agent-loop benchmark.
// usage: node stats-agent.mjs <results dir>
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const dir = process.argv[2];
const med = a => { const s = [...a].sort((x, y) => x - y); const n = s.length; return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : NaN; };
const rows = []; // {engine, mode, round, turn, ttft_ms, total_ms, prefilled}

for (const f of readdirSync(dir)) {
  const m = f.match(/^bfi-r(\d+)\.md$/);
  if (m) {
    for (const line of readFileSync(join(dir, f), 'utf8').split(/\r?\n/)) {
      const c = line.split('|').map(s => s.trim());
      if (c.length >= 8 && /^\d+$/.test(c[1]) && (c[2] === 'reuse' || c[2] === 'cold')) {
        rows.push({ engine: 'bfi', mode: c[2], round: +m[1], turn: +c[1], prefilled: +c[4], ttft_ms: +c[5], total_ms: +c[6] });
      }
    }
  }
  const j = f.match(/^(llamacpp|ik)-(reuse|cold)\.jsonl$/);
  if (j) {
    const lines = readFileSync(join(dir, f), 'utf8').split(/\r?\n/).filter(Boolean).map(l => JSON.parse(l));
    // Rounds are appended in order; turns restart at 1 each round.
    let round = 0;
    for (const r of lines) { if (r.turn === 1) round++; rows.push({ engine: j[1], mode: j[2], round, turn: r.turn, prefilled: r.prompt_n, ttft_ms: r.ttft_ms, total_ms: r.total_ms }); }
  }
}

const out = [];
for (const engine of ['bfi', 'llamacpp', 'ik']) {
  for (const mode of ['reuse', 'cold']) {
    const sel = rows.filter(r => r.engine === engine && r.mode === mode);
    if (!sel.length) continue;
    const rounds = [...new Set(sel.map(r => r.round))].sort();
    const t1 = rounds.map(k => sel.find(r => r.round === k && r.turn === 1)?.ttft_ms);
    const rest = rounds.map(k => med(sel.filter(r => r.round === k && r.turn > 1).map(r => r.ttft_ms)));
    const sum = rounds.map(k => sel.filter(r => r.round === k).reduce((a, r) => a + r.ttft_ms, 0));
    const tot = rounds.map(k => sel.filter(r => r.round === k).reduce((a, r) => a + r.total_ms, 0));
    const pre = med(sel.filter(r => r.turn > 1).map(r => r.prefilled));
    out.push({ engine, mode, rounds: rounds.length, prefilled_turns2plus: pre,
      turn1_ttft_ms: t1.map(x => +x.toFixed(0)), turn1_median: +med(t1).toFixed(0),
      rest_ttft_ms_per_round: rest.map(x => +x.toFixed(0)), rest_median: +med(rest).toFixed(0),
      sum_ttft_ms_per_round: sum.map(x => +x.toFixed(0)), sum_ttft_median: +med(sum).toFixed(0),
      sum_turn_ms_median: +med(tot).toFixed(0) });
  }
}
for (const o of out) console.log(JSON.stringify(o));
