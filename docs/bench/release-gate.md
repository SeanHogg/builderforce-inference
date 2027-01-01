# Matched-performance release gate

`bench/release-gate.mjs` decides whether a candidate build has a proven performance regression
against a baseline, from one `results.json` of `bench/engines-bench.mjs`. It is generic (any two
engine names) but is wired for one job: `cli-release.yml`'s `bench-gate` job, which calls
`bench-engines.yml` with `gate=true` to compare the release commit (`bfi_b`) against the last
**published** `bfi-v*` release (`bfi_a`) before `publish` may run.

## The criterion

A regression is reported for a model only when **all** of these hold, per metric — decode
(`tg128_lb` when both sides have it, i.e. two bfi builds: like-for-like, no sampling in the timed
window — see `tg-llama-bench-method.md`; else `tg128`) **and** prompt processing (`pp512`):

1. **Matched workloads.** Both engines come from the same `results.json`, which is one job on one
   runner: one thread count (`meta.threads`), one token workload (`meta.pp`/`meta.tg` = pp512 +
   tg128), and the model files pinned by SHA256 (`meta.models_sha256`, downloaded by HF revision
   and hash-checked in the workflow).
2. **Interleaved rounds.** Both engines have samples in the same round numbers — the bench
   alternates engine order every round, so neither build always runs first or last.
3. **Enough clean samples.** Each side has at least 3 clean samples (failed runs and runs
   excluded for other-machine load do not count; a short tg128 run's tg does not count).
4. **Median drop strictly over 5%.** `median(baseline) − median(candidate)` over
   `median(baseline)` is **strictly** greater than 0.05. Exactly 5% is not a regression.
5. **Repeatable**, in either of two ways:
   - **separated ranges** — the candidate's best sample is below the baseline's worst
     (`max(candidate) < min(baseline)`); or
   - **every paired round slower** — for every round where both sides have a clean sample
     (at least 3 such pairs), the candidate's round value is strictly below the baseline's.
     Rounds are interleaved, so a pair shares the machine's moment; this keeps one anomalously
     good run from hiding a consistent drop (e.g. candidate pp of 60, 60, 100.5 against a 100
     baseline is a 40% regression, not "within spread"). Rounds that disagree are genuinely
     inconclusive.

## Statuses and exit codes

The gate's status is the worst cell over all models and metrics. Anything but `pass`,
`no-baseline` and `noisy` **fails closed** (nonzero exit, blocking the release):

| status | meaning | exit |
|---|---|---|
| `pass` | no cell meets the regression bar | 0 |
| `no-baseline` | candidate and baseline are the same revision (first release) | 0 |
| `noisy` | a median drop over 5% whose rounds disagree — genuinely inconclusive | 0 |
| `regression` | a cell meets every condition above | 1 |
| `invalid` | broken or mismatched evidence (missing file, engines not in the report, different rounds a side, unpinned models, non-positive median) | 2 |
| `insufficient` | a side has fewer than 3 clean samples — including when every candidate run failed | 3 |

`insufficient`, `noisy`, `invalid` and `no-baseline` are reported as themselves — never as a
regression. `insufficient` failing closed means a candidate that could not produce three clean
runs (a build that crashes on every round included) cannot release on the gate's silence.
`noisy` stays non-blocking but is a warning in the log: the gate proves regressions, it does not
prove their absence from data that cannot speak.

## Override

A blocking result (`regression`, `invalid`, `insufficient`) can be overridden only explicitly:
dispatch `cli-release.yml` (or `bench-engines.yml` with `gate=true`) with
`gate_override_reason` set to a non-empty reason. The gate still runs and its result is still
computed; the step then writes `bench-out/gate-override.json` — reason, gate status, actor and
triggering actor, workflow, run id/attempt, run URL, arch, both revisions, timestamp — into the
`engines-bench-<arch>` artifact, echoes it to the job summary as `RELEASE GATE OVERRIDDEN`, and
raises a `::warning::`. There is no silent bypass: an override is an artifact with a name and a
reason attached.

## Baseline, timeouts, concurrency (the workflow side)

- **Baseline.** The `tag` job resolves the last *published* `bfi-v*` release via
  `gh release list` (drafts excluded — a failed or superseded release leaves its tag behind, and
  a tag is not evidence of a shipped baseline), intersected with `git tag --merged HEAD` on a
  full checkout so the baseline commit always resolves. No published predecessor (first release)
  → both sides get the release commit → the gate reports `no-baseline`.
- **Timeouts.** The hub model downloads (20 min), the llama.cpp prebuilt download (10 min), the
  llama.cpp / ik_llama.cpp source builds (45 min each) and the bfi builds (60 min) have step
  timeouts; a stalled network or build fails the gate instead of hanging a release.
- **Concurrency.** Manual dispatches share the `bench-engines-manual` group as before; release
  gates run in `bench-engines-release-<ref>`, so a later manual bench cannot cancel a *queued*
  release gate (a pending run in a shared group is superseded by the next arrival even with
  `cancel-in-progress: false`).

## How to run

Against any engines-bench `results.json` (e.g. a downloaded `engines-bench-<arch>` artifact):

```sh
node bench/release-gate.mjs --results bench-out/results.json --x bfi_b --y bfi_a --out bench-out
# exit 0 pass/no-baseline/noisy, 1 regression, 2 invalid, 3 insufficient
```

Options: `--threshold 0.05` (the median-drop bar), `--min-samples 3` (defaults to the report's
`meta.min_samples`). Writes `gate.json` and `gate.md` next to the results when `--out` is given.

End to end, by hand: dispatch **Bench engines** with `bfi_a`/`bfi_b` and `gate=true` (off by
default). In the release it runs on its own: `cli-release.yml` resolves the baseline in the
`tag` job, and `publish` needs the `bench-gate` job on both architectures. A dry run runs the
gate too, so the rehearsed path is the published one.

Tests: `node --test bench/release-gate.test.mjs` (boundaries around the 5% bar, 5% exact,
anomalously good run vs paired rounds, disagreeing-round noise, pp512 both directions, failed/
loaded rows, insufficient-is-closed including an all-failed candidate, round mismatch, either
engine order, no-baseline).
