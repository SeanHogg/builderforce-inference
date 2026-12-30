// Run: node --test bench/arch-parity.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { parseParityArgs, firstDivergence, compareRun, toMarkdown, topOf, failed, templateCheck, warningsOf, N_TOKENS, TEMPLATE_GAPS } from './arch-parity.mjs';
import { CANDIDATES, CONTROLS, ERROR_FACTORS, MAX_CONTROL_SPREAD, MAX_FLIP_MARGIN, MAX_REFERENCE_DISTANCE, STEP_SUPPORT, candidatesOf, logprobDiff, stepLookup } from './parity-verdict.mjs';

test('parseParityArgs takes the server, the bfi example and name=path models', () => {
  const o = parseParityArgs(['--server', '/s', '--bfi', '/b', '--model', 'llama=/m/a.gguf', '--model', 'phi3=/m/b=c.gguf', '--threads', '2']);
  assert.deepEqual(o, { server: '/s', bfi: '/b', model: [['llama', '/m/a.gguf'], ['phi3', '/m/b=c.gguf']], threads: 2, n: N_TOKENS, out: 'parity-out', prompts: [] });
  assert.deepEqual(parseParityArgs(['--server', '/s', '--bfi', '/b', '--model', 'a=b', '--prompts', 'past-8k long']).prompts, ['past-8k', 'long']);
  assert.throws(() => parseParityArgs(['--server', '/s', '--bfi', '/b']), /required/);
  assert.throws(() => parseParityArgs(['--engine', 'x']), /unknown option --engine/);
  assert.throws(() => parseParityArgs(['--n']), /missing value/);
  assert.throws(() => parseParityArgs(['stray']), /unexpected argument/);
});

test('regression_a_model_or_prompt_given_twice_is_refused', () => {
  // regression: rows are kept by name, so the second model's rows replaced the first's failures.
  const args = (...more) => ['--server', '/s', '--bfi', '/b', '--model', 'llama=/m/a.gguf', ...more];
  assert.throws(() => parseParityArgs(args('--model', 'llama=/m/b.gguf')), /model llama is given twice/);
  assert.throws(() => parseParityArgs(args('--prompts', 'prose long prose')), /prompt prose is given twice/);
});

test('firstDivergence is the first differing index, a length difference included', () => {
  assert.equal(firstDivergence([1, 2, 3], [1, 2, 3]), -1);
  assert.equal(firstDivergence([1, 2, 3], [1, 9, 3]), 1);
  assert.equal(firstDivergence([1, 2], [1, 2, 3]), 2);
  assert.equal(firstDivergence([], []), -1);
});

test('compareRun keeps the model and the tokenizer verdicts apart', () => {
  const r = compareRun('gemma3', { prompt: [2, 5], generated: [7, 8] }, { tokenized: [2, 6], generated: [7, 8] });
  assert.equal(r.generatedEqual, true);
  assert.equal(r.tokenizerEqual, false);
  assert.equal(r.tokenizerDivergesAt, 1);
  const bad = compareRun('llama', { prompt: [1], generated: [3, 4] }, { tokenized: [1], generated: [3, 5] });
  assert.deepEqual([bad.generatedEqual, bad.divergesAt, bad.tokenizerEqual], [false, 1, true]);
});

// Two steps; llama.cpp then prefers token 3 over 4 by `gap` at step 1.
const step = (id, ...top) => ({ id, top: top.map(([t, logprob]) => ({ id: t, logprob })) });
const base = (gap) => ({ prompt: [1], generated: [7, 3], steps: [step(7, [7, -0.1], [8, -3]), step(3, [3, -1], [4, -1 - gap], [5, -4])] });
// bfi prefers 4 over 3 by `gap` there; every other log-prob is llama.cpp's plus `shift`.
const bfiOf = (gap, shift = 0) => ({
  tokenized: [1],
  generated: [7, 4],
  forced: [
    { argmax: 7, argmax_logprob: -0.1 + shift, logprobs: [-0.1 + shift, -3 + shift] },
    { argmax: 4, argmax_logprob: -1, logprobs: [-1 - gap, -1, -4 + shift] },
  ],
});
// bfi with llama.cpp's own ids, every log-prob moved by `shift`.
const sameIds = (shift) => {
  const bfi = bfiOf(0, shift);
  bfi.generated[1] = 3;
  bfi.forced[1] = { argmax: 3, argmax_logprob: -1 + shift, logprobs: [-1 + shift, -1.02 + shift, -4 + shift] };
  return bfi;
};
// llama.cpp's steps with every log-prob moved by `d`, so the plain run's max = mean error = |d|.
const moved = (llama, d) => llama.steps.map((s) => ({ ...s, top: s.top.map((t) => ({ ...t, logprob: t.logprob + d })) }));
const reference = (llama, d) => ({ type: 'F32', steps: moved(llama, d) });
const judged = (llama, bfi, d, controls = []) => compareRun('m', llama, bfi, controls, reference(llama, d));
// A run of two candidates; llama.cpp is 0.1 off the reference everywhere, bfi too but for
// `error` at step 4. 32 steps, as in CI: over fewer the mean sees a wrong step first.
const fullRun = { prompt: [1], generated: Array(N_TOKENS).fill(3), steps: Array.from({ length: N_TOKENS }, () => step(3, [3, -1], [4, -2])) };
const oneStepOff = (error) => {
  const forced = Array.from({ length: N_TOKENS }, (_, i) => (i === 4 ? error : 0.1)).map((e) => ({ argmax: 3, argmax_logprob: -0.9 - e, logprobs: [-0.9 - e, -1.9 - e] }));
  return { tokenized: [1], generated: fullRun.generated, forced };
};
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} vs ${b}`);
const md = (r) => toMarkdown([r], { prompt: 'hi', n: 2 });

test('toMarkdown lists every model, errors included', () => {
  const ok = compareRun('llama', base(0.02), sameIds(0.05), [], reference(base(0.02), 0.05));
  const md = toMarkdown([ok, { name: 'phi3', error: 'a|b' }, { name: 'gemma3', error: 'first\n  second' }], { prompt: 'hi', n: 32, llamaTag: 'b13628' });
  assert.match(md, /\| llama \| identical \| - \| identical \|/);
  assert.match(md, /\| phi3 \| NO RESULT: a\/b \|/);
  assert.match(md, /\| gemma3 \| NO RESULT: first second \|/);
  assert.match(md, /llama\.cpp b13628/);
});

test('differing ids pass as within noise when bfi is as close to the reference as llama.cpp, never as identical', () => {
  // errors: llama.cpp 0.05 everywhere; bfi 0.02 (0.03 - 0.05), 0.06 and 0.03
  const r = judged(base(0.02), bfiOf(0.01, 0.03), 0.05);
  assert.deepEqual([r.verdict, r.reasons, r.generatedEqual, failed(r)], ['within-noise', [], false, false]);
  near(r.closeness.meanLimit, ERROR_FACTORS.mean * 0.05);
  near(r.closeness.steps[0].limit, ERROR_FACTORS.step * 0.05);
  near(r.closeness.bfi.max, 0.06);
  assert.match(md(r), /\| m \| WITHIN NOISE \(ids differ\) \| 1 \| identical \| F32 \| 0\.0300 \| 0\.0500 \| 0\.0750 \| 1 \| 0\.0367 \| 0\.3500 \|/);
});

test('bfi may be far from llama.cpp when it is near the reference, and not the reverse', () => {
  assert.equal(judged(base(0.02), sameIds(0.5), 0.5).verdict, 'identical');
  const r = judged(base(0.02), sameIds(-0.5), 0.5);
  assert.deepEqual([r.verdict, failed(r)], ['drift', true]);
});

test('regression: identical ids with log-probs off the reference are a drift and fail', () => {
  const r = judged(base(0.02), sameIds(-0.05), 0.05);
  assert.deepEqual([r.verdict, failed(r), r.closeness.disagreements], ['drift', true, []]);
  assert.match(md(r), /\| m \| DRIFT \(identical ids, log-probs off\) \| - \| identical \| F32 \| 0\.1000 \|/);
  assert.deepEqual(r.reasons, ["bfi's mean error 0.1000 > 1.5 x llama.cpp's 0.0500"]);
});

test('regression: one wrong step fails, though the mean over the run hides it', () => {
  const wrong = judged(fullRun, oneStepOff(0.9), 0.1);
  assert.deepEqual([wrong.verdict, failed(wrong)], ['drift', true]);
  assert.deepEqual(wrong.reasons, ["bfi's error at step 4 0.9000 > 7 x llama.cpp's 0.1000"]);
  assert.equal(judged(fullRun, oneStepOff(0.6), 0.1).verdict, 'identical');
  const fragile = { name: 'fa-off', steps: moved(fullRun, 0) };
  fragile.steps[4] = moved(fullRun, -0.1)[4]; // 0.2 off the reference there
  assert.equal(judged(fullRun, oneStepOff(0.9), 0.1, [fragile]).verdict, 'identical', 'llama.cpp is off there too');
  assert.match(judged(fullRun, oneStepOff(1.6), 0.1, [fragile]).reasons.join('; '), /at step 4 1\.6000 > 7 x llama\.cpp's 0\.2000/);
});

test('regression: a reference that cannot be judged by is an error, not a verdict', () => {
  const [llama, bfi] = [base(0.02), sameIds(0.05)];
  assert.throws(() => judged(llama, bfi, 0), /no error against the reference/);
  assert.throws(() => judged(llama, bfi, MAX_REFERENCE_DISTANCE + 0.1), /mean error against the reference is 0\.8500 > 0\.75: it is not the same model/);
});

test('regression: llama.cpp runs that cannot be judged by are an error, whatever bfi did', () => {
  const [llama, bfi] = [base(0.02), sameIds(0.05)];
  const control = (change) => {
    const steps = moved(llama, 0.01);
    change(steps);
    return [{ name: 'fa-off', steps }];
  };
  const withReference = (change) => {
    const ref = reference(llama, 0.05);
    change(ref.steps);
    return () => compareRun('m', llama, bfi, [], ref);
  };
  const withControl = (change) => () => judged(llama, bfi, 0.05, control(change));
  withControl(() => {})(); // the unchanged runs are judged
  // fed other ids, or not all of them
  assert.throws(withControl((steps) => (steps[1].id = 4)), /fa-off was fed 4 at step 1, the plain run 3/);
  assert.throws(withReference((steps) => (steps[0].id = 8)), /reference was fed 8 at step 0, the plain run 7/);
  assert.throws(withControl((steps) => steps.pop()), /fa-off has 1 steps, the plain run 2/);
  // a candidate of llama.cpp's own without a log-prob
  assert.throws(withControl((steps) => steps[0].top.pop()), /no usable log-prob for some of llama\.cpp's candidates in: llama\.cpp fa-off/);
  assert.throws(withReference((steps) => steps[0].top.pop()), /the reference gave no usable log-prob for 1 of llama\.cpp's candidates/);
});

test('regression: a control far further off than the plain run is an error, not a wide limit', () => {
  // regression: plain 0.1, control 0.95, bfi 1.3 off everywhere was 'identical'
  const llama = base(0.02);
  const off = (d) => [{ name: 'fa-off', steps: moved(llama, 0.1 + d) }];
  assert.throws(() => judged(llama, sameIds(1.4), 0.1, off(0.95)), /fa-off's mean error 0\.9500 > 1\.75 x the plain run's 0\.1000: that control is broken/);
  assert.equal(judged(llama, sameIds(0.1), 0.1, off(0.1 * MAX_CONTROL_SPREAD - 0.01)).verdict, 'identical');
});

test("bfi's largest single error is shown, without a warning when llama.cpp has none as large", () => {
  const larger = md(judged(base(0.02), sameIds(-0.01), 0.05));
  assert.match(larger, /\| 0\.0600 \|\n/);
  assert.doesNotMatch(larger, /WARNING/);
});

test('a step warns over 4 x and fails over 7 x of llama.cpp\'s error, and not below', () => {
  const at = (ratio) => {
    const r = judged(fullRun, oneStepOff(ratio * 0.1), 0.1);
    return [failed(r), warningsOf({ ...r, name: 'llama/code' })];
  };
  const warning = (ratio) => [`llama/code: bfi's error at step 4 is ${ratio} x llama.cpp's (warns over 4 x, fails over 7 x)`];
  assert.deepEqual([ERROR_FACTORS.stepWarning, ERROR_FACTORS.step], [4, 7]);
  assert.deepEqual(at(3.9), [false, []]);
  assert.deepEqual(at(4.1), [false, warning('4.10')]);
  assert.deepEqual(at(6.9), [false, warning('6.90')]);
  assert.deepEqual(at(7.1), [true, warning('7.10')]);
  assert.match(md(judged(fullRun, oneStepOff(0.5), 0.1)), /\n- WARNING m: bfi's error at step 4 is 5\.00 x/);
  assert.deepEqual(warningsOf({ name: 'm', error: 'no server' }), []);
});

// Four steps of ten candidates, token 0 above the others by `margin`; the reference is 0.5 off
// llama.cpp everywhere. bfi is llama.cpp but puts token 1 first at the last step.
const wrongPick = (margin) => {
  const top = Array.from({ length: CANDIDATES }, (_, id) => [id, id === 0 ? -0.1 : -0.1 - margin - id / 100]);
  const llama = { prompt: [1], generated: [0, 0, 0, 0], steps: Array.from({ length: 4 }, () => step(0, ...top)) };
  const logprobs = top.map(([, lp]) => lp);
  const forced = llama.steps.map(() => ({ argmax: 0, argmax_logprob: -0.1, logprobs }));
  forced[3] = { argmax: 1, argmax_logprob: -0.09, logprobs: logprobs.with(1, -0.09) };
  return judged(llama, { tokenized: [1], generated: [0, 0, 0, 1], forced }, 0.5);
};

test('regression: a wrong choice fails by the margin it overturns, though the errors stay in bounds', () => {
  // regression: in real runs with one bfi step changed, a choice the reference had 27 nats
  // below llama.cpp's was 'within-noise', one candidate of ten being all that was wrong.
  const wrong = wrongPick(3);
  assert.deepEqual([wrong.verdict, failed(wrong), wrong.reasons], ['different', true, ["at token 3 bfi picks 1, which the reference puts 3.0100 below llama.cpp's 0 (at most 2)"]]);
  assert.deepEqual([wrongPick(MAX_FLIP_MARGIN - 0.05).verdict, wrongPick(MAX_FLIP_MARGIN + 0.05).verdict], ['within-noise', 'different']);
});

test('regression: a control wrong at one step does not widen the limit there, and is an error when far off', () => {
  // regression: one control step 14 x off left its whole-run mean in bounds and took bfi's
  // limit there from 2.5 to 34.5 nats.
  const control = (error) => {
    const steps = moved(fullRun, 0);
    steps[4] = moved(fullRun, 0.1 - error)[4];
    return [{ name: 'fa-off', steps }];
  };
  const limitAt = (controls) => judged(fullRun, oneStepOff(0.1), 0.1, controls).closeness.steps[4].limit;
  near(limitAt(control(0.15)), ERROR_FACTORS.step * 0.15);
  near(limitAt(control(0.6)), ERROR_FACTORS.step * STEP_SUPPORT * (31 * 0.1 + 0.1) / 32);
  // a repeat of the odd run does not vouch for it
  near(limitAt([...control(0.6), ...control(0.6)]), ERROR_FACTORS.step * STEP_SUPPORT * 0.1);
  assert.throws(() => limitAt(control(0.75)), /llama\.cpp's fa-off run is 7\.50 x as far off as its other runs at step 4 \(at most 7 x, as for bfi\): it is broken there/);
  // the plain run is held to the same
  const odd = structuredClone(fullRun);
  odd.steps[4] = moved(fullRun, -0.65)[4];
  const ref = reference(fullRun, 0.1);
  const bfi = oneStepOff(0.1);
  assert.throws(() => compareRun('m', odd, bfi, [{ name: 'fa-off', steps: fullRun.steps }], ref), /llama\.cpp's plain run is 7\.50 x as far off/);
});

test('regression: one wrong candidate that does not become the choice fails', () => {
  // regression: in real runs a candidate up to 26 nats off, still below the top one, passed: one
  // of ten hardly moves its step's mean.
  const top = Array.from({ length: CANDIDATES }, (_, id) => [id, id === 0 ? -0.1 : -12 - id]);
  const llama = { prompt: [1], generated: [0, 0, 0, 0], steps: Array.from({ length: 4 }, () => step(0, ...top)) };
  const withError = (error, controls = [], second = 0) => {
    const forced = llama.steps.map(() => ({ argmax: 0, argmax_logprob: -0.1, logprobs: top.map(([, lp]) => lp) }));
    forced[2].logprobs[5] += 0.5 + error; // the reference is 0.5 above llama.cpp everywhere
    forced[1].logprobs[5] += second && 0.5 + second;
    return judged(llama, { tokenized: [1], generated: llama.generated, forced }, 0.5, controls);
  };
  // the step's own limit, 7 x 0.5, is above 3.5 x the largest single error, 0.5
  assert.deepEqual([withError(3.4).verdict, withError(3.6).verdict], ['identical', 'drift']);
  assert.deepEqual(withError(3.6).reasons, ["bfi is 3.6000 off on one candidate at step 2, at most 3.5000 (llama.cpp's largest in the run is 0.5000)"]);
  // all that is wrong: a label of its own, and still a failure
  const alone = withError(3.6);
  assert.deepEqual([alone.candidateOnly, failed(alone), withError(3.4).candidateOnly], [true, true, false]);
  assert.match(md(alone), /\| m \| DRIFT \(identical ids, log-probs off\), candidate only \|/);
  assert.match(md(alone), /"candidate only": one candidate is all that is over a limit/);
  // not with a second candidate, or with another fault
  assert.equal(withError(3.6, [], 3.6).candidateOnly, false);
  assert.equal(withError(36).candidateOnly, false, 'the step is over its limit too');
  assert.equal(compareRun('m', llama, { ...alone.bfi, tokenized: [2] }, [], reference(llama, 0.5)).candidateOnly, false);
  // a single error of llama.cpp's own widens it by the factor, one run alone at most twofold
  const control = (extra) => {
    const steps = moved(llama, 0);
    steps[0].top[3].logprob -= extra;
    return [{ name: 'fa-off', steps }];
  };
  near(withError(0, control(0.4)).closeness.steps[2].candidateLimit, ERROR_FACTORS.step * (0.5 + 0.4 / 40));
  near(withError(0, control(4)).closeness.steps[2].candidateLimit, Math.max(ERROR_FACTORS.candidate * STEP_SUPPORT * 0.5, ERROR_FACTORS.step * (0.5 + 4 / 40)));
});

test('regression: a control bit-identical to the plain run is reported as not exercised', () => {
  const llama = base(0.02);
  const r = judged(llama, sameIds(0.05), 0.05, [{ name: 'no-repack', steps: moved(llama, 0) }, { name: 'fa-off', steps: moved(llama, 0.01) }]);
  assert.match(md(r), /llama\.cpp no-repack \(not exercised: bit-identical to the plain run\) vs reference/);
  assert.match(md(r), /llama\.cpp fa-off vs reference/);
});

test('regression: the report says when the plain run had flags of its own, and only then', () => {
  // regression: a control that repeats such a flag read as if repacking made no difference on that CPU.
  const llama = base(0.02);
  const r = judged(llama, sameIds(0.05), 0.05, [{ name: 'no-repack', steps: moved(llama, 0) }]);
  const withArgs = (llamaArgs) => toMarkdown([r], { prompt: 'hi', n: 2, llamaArgs });
  const line = '- m: every llama.cpp run had --no-repack, the plain one too; a control with only that repeats the plain run\n';
  const report = withArgs({ m: ['--no-repack'], other: [] });
  assert.ok(report.includes(line), report);
  assert.equal(report.replace(line, ''), md(r));
  assert.equal(withArgs({ m: [], other: [] }), md(r));
});

test('regression: equal ids without log-probs are unmeasured, never identical', () => {
  const r = compareRun('m', { prompt: [1], generated: [3] }, { tokenized: [1], generated: [3] });
  assert.deepEqual([r.verdict, failed(r), r.reasons], ['unmeasured', true, ['log-probabilities were not measured']]);
  assert.match(md(r), /\| m \| UNMEASURED \| - \|/);
});

test('regression: one outlier of llama.cpp does not excuse an error everywhere', () => {
  const llama = base(0.02);
  const outlier = { name: 'fa-off', steps: moved(llama, 0.05) };
  outlier.steps[0].top[1].logprob += 0.35; // mean 0.07
  const r = judged(llama, sameIds(0.35), 0.05, [outlier]);
  assert.equal(r.verdict, 'drift');
  assert.match(r.reasons.join('; '), /^bfi's mean error 0\.3000 > 1\.5 x llama\.cpp's 0\.0700$/);
});

test('the limit comes from the worst llama.cpp run, and every run is reported', () => {
  const llama = base(0.02);
  const r = judged(llama, sameIds(0.34), 0.1, [{ name: 'fa-off', steps: moved(llama, 0.27) }]);
  assert.equal(r.verdict, 'identical');
  assert.match(md(r), /m: llama\.cpp vs reference: max error 0\.1000/);
  assert.match(md(r), /m: llama\.cpp fa-off vs reference: max error 0\.1700/);
  assert.match(md(r), /m: bfi vs reference: max error 0\.2400/);
});

test('regression: every differing step is reported with the margin of every run and the side the reference takes', () => {
  const llama = base(0.02);
  llama.generated.push(9);
  llama.steps.push(step(9, [9, -1], [10, -1.5]));
  const bfi = bfiOf(0.01);
  bfi.generated.push(6); // free-running, so after the first divergence it says nothing
  bfi.forced.push({ argmax: 10, argmax_logprob: -1, logprobs: [-1.01, -1] });
  const ref = reference(llama, 0.4);
  ref.steps[2].top[1].logprob = -0.1; // the reference prefers bfi's 10 by 0.5
  const r = compareRun('m', llama, bfi, [{ name: 'fa-off', steps: moved(llama, 0.1) }], ref);
  assert.deepEqual(r.closeness.disagreements.map((d) => [d.at, d.llama, d.bfi]), [[1, 3, 4], [2, 9, 10]]);
  assert.match(md(r), /at token 1 llama\.cpp picks 3, bfi picks 4; the reference agrees with llama\.cpp\. 3 over 4 by: llama\.cpp 0\.0200, llama\.cpp fa-off 0\.0200, bfi -0\.0100, reference 0\.0200/);
  assert.match(md(r), /at token 2 llama\.cpp picks 9, bfi picks 10; the reference agrees with bfi\. 9 over 10 by: llama\.cpp 0\.5000, .*reference -0\.5000/);
  bfi.forced[2].argmax = 11; // not among llama.cpp's tokens
  const unlisted = compareRun('m', llama, bfi, [], ref);
  assert.equal(unlisted.verdict, 'different');
  assert.match(unlisted.reasons.join('; '), /at token 2 bfi's choice 11 could not be measured in: llama\.cpp, reference/);
});

test("bfi's choice is judged even when it is outside the compared candidates", () => {
  const top = Array.from({ length: CANDIDATES + 1 }, (_, i) => [i, -1 - i / 10]);
  const llama = { prompt: [1], generated: [0], steps: [step(0, ...top)] };
  const bfi = { tokenized: [1], generated: [CANDIDATES], forced: [{ argmax: CANDIDATES, argmax_logprob: -0.5, logprobs: top.slice(0, CANDIDATES).map(([, lp]) => lp) }] };
  const r = judged(llama, bfi, 0.1);
  assert.deepEqual([r.verdict, r.closeness.bfi.compared, r.closeness.bfi.maxId], ['different', CANDIDATES + 1, CANDIDATES]);
  // regression: llama.cpp's error on bfi's choice was part of what bfi's limits are multiples of
  const ref = reference(llama, 0.1);
  ref.steps[0].top[CANDIDATES].logprob += 9;
  near(compareRun('m', llama, bfi, [], ref).closeness.worstMean, 0.1);
});

test('missing numbers never pass', () => {
  const nan = sameIds(0);
  nan.forced[0].logprobs[1] = null; // serde_json writes NaN as null
  assert.match(judged(base(0.02), nan, 0.05).reasons.join(), /bfi gave no usable log-prob for 1/);
  assert.match(compareRun('m', { prompt: [1], generated: [3] }, { tokenized: [1], generated: [4] }).reasons[0], /not measured/);
});

test('a tokenizer difference fails whatever the model verdict', () => {
  const r = judged(base(0.02), { ...sameIds(0.05), tokenized: [2] }, 0.05);
  assert.deepEqual([r.verdict, failed(r)], ['identical', true]);
});

test("regression: a chat that bfi's own template renders differently fails, and says how", () => {
  const llama = { ...base(0.02), messages: [{ role: 'user', content: 'hi' }], renderings: { 'thinking on': '<|user|>hi', 'thinking off': '<|user|>hi' } };
  const chat = (rendered) => judged(llama, { ...sameIds(0.05), rendered }, 0.05);
  assert.deepEqual([failed(chat('<|user|>hi')), failed(chat('user: hi')), failed(chat(null))], [false, true, true]);
  assert.match(md(chat('user: hi')), /\| DIFFERENT \|[^]*llama\.cpp renders the chat as \{"thinking on":"<\|user\|>hi",.*, bfi as "user: hi"/);
});

test('the chat rendering names which of llama.cpp\'s it equals', () => {
  const llama = { messages: ['m'], renderings: { 'thinking on': 'a', 'thinking off': 'b' } };
  const check = (rendered) => templateCheck('qwen35/chat', llama, { rendered });
  assert.deepEqual([check('b').label, check('a').label, check('c').label], ['identical (thinking off)', 'identical (thinking on)', 'DIFFERENT']);
  assert.deepEqual([check('b').ok, check('a').ok, check('c').ok], [true, true, false]);
  assert.deepEqual(templateCheck('qwen35/prose', {}, {}), { label: '-', ok: true });
});

test('regression: a known template gap warns while it is there, and fails once the renderings match', () => {
  const llama = { ...base(0.02), messages: [{ role: 'user', content: 'hi' }], renderings: { 'thinking on': 'a', 'thinking off': 'a' } };
  const known = 'user: hi\nassistant:\n';
  const row = (rendered) => compareRun('llama-mistral/chat', llama, { ...sameIds(0.05), rendered }, [], reference(llama, 0.05));
  assert.deepEqual([failed(row(known)), failed(row('a'))], [false, true]);
  // regression: any other text passed too, an empty one included
  assert.deepEqual(['', null, `${known}x`].map((r) => [failed(row(r)), row(r).template.label, warningsOf(row(r))]), Array(3).fill([true, 'DIFFERENT', []]));
  assert.match(warningsOf(row(known)).join(), /llama-mistral\/chat: bfi renders the chat unlike llama\.cpp \(policy: .*no chat template/);
  assert.match(md(row('a')), /identical, but listed in TEMPLATE_GAPS/);
  for (const { why } of Object.values(TEMPLATE_GAPS)) assert.match(why, /^(bug|policy): /);
});

test('bfi passes that disagree in the same context are an error, not a verdict', () => {
  const bfi = bfiOf(0.01);
  bfi.forced[0].argmax = 8;
  assert.throws(() => compareRun('m', base(0.02), bfi, []), /disagree at token 0/);
});

test('logprobDiff gives max, mean and place, and counts what it could not compare', () => {
  const steps = [step(1, [1, -1], [2, -2]), step(3, [3, -1], [4, -3.4e38])];
  const candidates = candidatesOf(steps);
  assert.deepEqual(candidates[1].map((t) => t.id), [3], 'an underflowed probability is not a candidate');
  const d = logprobDiff(candidates, stepLookup([step(1, [1, -1.5]), step(3, [3, -1.25])]));
  assert.deepEqual(d, { max: 0.5, mean: 0.375, compared: 2, missing: 1, maxStep: 0, maxId: 1 });
  const many = step(0, ...Array.from({ length: CANDIDATES + 5 }, (_, i) => [i, -i - 1]));
  assert.equal(candidatesOf([many])[0].length, CANDIDATES);
});

test('regression: llama.cpp ids come from the raw log-probs, so an end token its sampler bans can win', () => {
  // regression: ignore_eos banned gemma3's <end_of_turn> (106) in llama.cpp only, and the
  // sampled 818 was compared with bfi's 106 as if the models differed.
  const response = { tokens: [818], completion_probabilities: [{ id: 818, logprob: -2, top_logprobs: [{ id: 106, token: '', bytes: [], logprob: -0.4 }, { id: 818, token: 'The', bytes: [], logprob: -2 }] }] };
  assert.deepEqual(topOf(response, 26)[0], { id: 106, logprob: -0.4 });
  assert.throws(() => topOf({ completion_probabilities: [] }, 3), /no top_logprobs at step 3/);
});

test('every control has a unique name, its own flags and a reason', () => {
  assert.equal(new Set(CONTROLS.map((c) => c.name)).size, CONTROLS.length);
  for (const c of CONTROLS) assert.ok(c.args.length > 0 && c.why, c.name);
});
