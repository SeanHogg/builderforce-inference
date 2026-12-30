import { stats } from '../../bench/engines-bench.mjs';

export function verdict(rows, identical) {
  const byBuild = name => rows.filter(s => s.build === name);
  const [base, test] = ['base', 'candidate'].map(byBuild);
  const median = (group, field) => stats(group.map(field)).median;
  const latency = turn => s => s.answers[turn].firstTextMs;
  const ratio = turn => median(test, latency(turn)) / median(base, latency(turn));
  const addedMiB = (median(test, s => s.peakBytes) - median(base, s => s.peakBytes)) / (2 ** 20);
  const minReuse = Math.min(...test.map(s => s.answers.follow.cached / s.answers.follow.prompt));
  const replayMs = median(test, latency('replay')) - median(base, latency('replay'));
  const initialRatio = ratio('initial');
  const followRatio = ratio('follow');
  const passed = identical && base.length === 3 && test.length === 3 && minReuse >= 0.90 && followRatio <= 0.10
    && addedMiB <= 160 && initialRatio < 1.05 && replayMs < 10;
  return { passed, identical, minReuse, followRatio, addedMiB, initialRatio, replayMs };
}
