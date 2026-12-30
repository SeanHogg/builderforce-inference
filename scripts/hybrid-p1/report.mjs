import assert from 'node:assert/strict';
import { stats } from '../../bench/engines-bench.mjs';
import { contexts, controls, sha, turns } from './fixtures.mjs';

function range(values, divide = 1) {
  assert(values.every(x => Number.isFinite(x) && x >= 0));
  const { min, median, max } = stats(values);
  const f = n => (n / divide).toFixed(2);
  return f(median) + ' (' + f(min) + '-' + f(max) + ')';
}

export function report(samples, manifest) {
  const { rounds, binaries, cpu, threads } = manifest;
  const errors = [];
  const builds = Object.keys(binaries);
  assert.equal(samples.length, rounds * builds.length * controls.length * 7);
  const cli = [], sessions = [];
  for (const model of controls) for (const context of contexts) {
    const expected = new Map();
    const requests = turns(context);
    function compare(name, value, position) {
      if (!expected.has(name)) expected.set(name, value);
      if (expected.get(name) !== value) errors.push(position + ' differs on ' + name);
    }
    for (const build of builds) {
      const id = [model.name, context, build].join(' ');
      function group(mode) {
        const rows = samples.filter(r => r.build === build && r.model === model.name && r.context === context && r.mode === mode);
        assert.deepEqual(rows.map(r => r.round), Array.from({ length: rounds }, (_, i) => i + 1));
        return rows.map(r => r.result);
      }
      const runs = group('cli');
      runs.forEach((r, i) => compare('CLI', [r.ppPromptTokens, r.completionTokens, r.outputHash].join('/'), id + ' r' + (i + 1)));
      const column = (k, divisor) => range(runs.map(r => r[k]), divisor);
      cli.push([id, runs[0].ppPromptTokens, column('ppTokensPerSec'),
        context === 'short' ? range(group('fixed').map(r => r.rate)) : 'same test',
        runs.every(r => r.completionTokens === 64) ? column('tgTokensPerSec') : 'short',
        column('loadMs'), column('peakMemoryBytes', 2 ** 20), column('residentBytes', 2 ** 20)]);
      for (const mode of ['off', 'on']) {
        const sessionsForMode = group(mode);
        for (const name of Object.keys(requests)) {
          const rows = sessionsForMode.map(s => s.answers[name]);
          const key = name === 'follow' ? 'follow' : 'start';
          for (const [i, a] of rows.entries()) {
            const position = [id, mode, name, 'r' + (i + 1)].join(' ');
            assert.equal(a.requestHash, sha(requests[name]));
            compare(key, [a.requestHash, a.outputHash, a.prompt, a.generated, a.finish].join('/'), position);
            if ((mode === 'off' || name === 'initial') && a.cached !== 0) errors.push(position + ' unexpectedly hit the cache');
            if (mode === 'on' && name === 'replay' && a.cached === 0) errors.push(position + ' missed replay');
            if (context === '2k' && (a.prompt < 1900 || a.prompt > 2200)) errors.push(position + ' outside 2k window');
          }
          const first = name === 'initial';
          sessions.push([id, mode, name, rows[0].prompt, rows[0].generated, range(rows.map(r => r.cached)),
            range(rows.map(r => r.firstTextMs)), range(rows.map(r => r.endToEndTokensPerSec)),
            first ? range(sessionsForMode.map(r => r.loadMs)) : '-',
            first ? range(sessionsForMode.map(r => r.peakBytes), 2 ** 20) : '-']);
        }
      }
    }
  }
  const table = (head, rows) => [head, head.map(() => '---'), ...rows].map(r => '| ' + r.join(' | ') + ' |').join('\n');
  const summary = [
    '# Hybrid and dense CPU controls',
    cpu + ', ' + threads + ' threads. ' + builds.map(b => b + ' ' + binaries[b].git).join(', ') + '.',
    controls.map(m => m.name + ' = ' + m.file).join(', ') + '. Checkpoint SHA-256 ' + manifest.replayHash + '.',
    'Median (minimum-maximum) across ' + rounds + ' clean rounds. Compare revisions within one job and require disjoint ranges. CLI load starts a fresh process with the OS file cache uncontrolled. Fixed decode runs 64 steps from an empty cache once per round. Greedy uses a separate short prompt. A short completion has no comparable greedy rate.',
    table(['Model context build', 'Prompt tokens', 'Prompt t/s', 'Fixed t/s', 'Greedy t/s', 'Load ms', 'Peak RSS MiB', 'Retained MiB'], cli),
    'Each native CPU session loads a fresh model, streams one turn, replays it verbatim and runs a fixed follow-up. Off disables the prefix cache. On allows 1 GiB. Cached counts show actual reuse. First text measures time from chat submission to the first nonblank content delta, including any reasoning text. End-to-end completion t/s includes prompt processing. The initial row carries load time and peak RSS for the whole session.',
    table(['Model context build', 'Cache', 'Turn', 'Prompt', 'Generated', 'Cached', 'First text ms', 'End-to-end t/s', 'Load ms', 'Peak RSS MiB'], sessions),
    errors.length ? '## Disagreements\n\n' + errors.join('\n\n') : 'The output hashes and token counts matched for each identical request across rounds, budgets and tested builds. This checks reproducibility, not factual quality.',
  ].join('\n\n') + '\n';
  return { summary, errors };
}
