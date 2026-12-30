//! `bfi bench`: llama-bench style pp/tg, plus plain-vs-speculative decode comparisons
//! (prompt lookup on a copy-heavy prompt, a draft model on ordinary prompts).
//!
//! Every run is timed by the one generation clock (`bfi_runtime::serve_metrics`): pp is
//! its prefill rate, tg and the comparisons its decode rate, so `bfi bench`, `bfi run
//! --metrics-json` and `bfi serve` share one tokens-per-second definition.

use anyhow::{bail, Result};
use bfi_runtime::serve_metrics::{
    decode_forwards, timed_generate, timed_load, tokens_per_sec, GenerationTiming, ServeMetrics,
};
use bfi_runtime::{render_prompt, ChatMessage, ChatTemplate, Engine, SampleParams, SpecStats};
use serde_json::json;

mod paging;

use self::paging::{cold_run, peak_memory_bytes, peak_memory_line, ExpertRun};
use crate::cli::EngineFlags;
use crate::store::{format_bytes, resolve_local_model};

/// `--metrics-json` prints one plain run and no comparison, so a speculative mode asked for
/// beside it is refused, never silently dropped.
fn check_metrics_json(flags: &EngineFlags) -> Result<()> {
    let mode = match flags {
        EngineFlags { spec_lookup: true, .. } => "--spec-lookup",
        EngineFlags { draft_model: Some(_), .. } => "--draft-model",
        _ => return Ok(()),
    };
    bail!("--metrics-json reports plain decode only: leave out {mode}, or leave out --metrics-json to compare the two")
}

pub fn run(model: &str, pp: usize, tg: usize, flags: &EngineFlags, metrics_json: bool) -> Result<()> {
    if metrics_json {
        check_metrics_json(flags)?;
    }
    let local = resolve_local_model(model)?;
    let path = local.path.clone();
    let opts = local.options(flags);
    let lookup = opts.spec_lookup;
    // Loaded with the lookup, so a device that cannot run it is refused (or, by `fastest`, not
    // chosen) before anything is measured.
    let (mut engine, load_ms) = timed_load(&path, opts).map_err(|e| crate::commands::load_error(&path, e))?;
    crate::commands::report_device("bfi", &engine);
    // pp/tg are measured with plain decode; the speculative modes are compared below.
    engine.set_spec_lookup(None)?;
    let draft_len = flags.draft_len;
    engine.set_draft_len(0)?;
    let prompt: String = "The ".repeat(pp.max(1));

    let (pp_run, pp_read) = cold_run(&mut engine, &prompt, greedy(1))?;
    // The tg run starts from an empty prefix cache, so it is a cold serve-style call: with
    // `--metrics-json` it IS the `own_model.serve` sample (its cacheHit and firstTokenMs
    // describe a first request, and decodeTokensPerSec is the tg rate, not a second run's).
    // Paged experts that the pp run read may still be in memory.
    let (tg_run, tg_read) = cold_run(&mut engine, "Hi", greedy(tg))?;
    let r = rates(&pp_run.timing, &tg_run.timing, tg);

    if metrics_json {
        let mut extra = local.span_extra(model);
        if std::env::var_os("BFI_TUNE_SAMPLE").is_some() {
            use sha2::{Digest, Sha256};
            extra.extend([
                ("threads", json!(bfi_core::current_threads())),
                ("outputHash", json!(hex::encode(Sha256::digest(tg_run.text.as_bytes())))),
            ]);
        }
        extra.extend([
            ("ppTokensPerSec", json!(r.pp_ts)),
            ("tgTokensPerSec", json!(r.tg_ts)),
            ("ppPromptTokens", json!(pp_run.timing.prompt_tokens)),
            ("prefillGroups", json!(bfi_core::prefill_groups())),
            ("peakMemoryBytes", json!(peak_memory_bytes())),
        ]);
        extra.extend(tg_read.iter().flat_map(ExpertRun::metrics));
        println!("{}", ServeMetrics::of(load_ms, &engine, &tg_run).to_json(&extra));
        return Ok(());
    }

    let row = Row {
        model: path.display().to_string(),
        size: format_bytes(bfi_gguf::model_files(&path).iter().filter_map(|file| file.metadata().ok()).map(|m| m.len()).sum()),
        backend: engine.device_report().device.clone(),
    };
    println!("| model | size | backend | test | t/s |");
    row.print(&format!("pp{pp}"), r.pp_ts);
    row.print(&format!("tg{tg}"), r.tg_ts);
    // llama-bench's tg method, as its own row beside the engine-path one (never replacing it).
    match engine.time_forward_only(tg) {
        Ok(run) => row.print(&lb_test_name(tg), tokens_per_sec(run.forwards, run.secs)),
        Err(e) => eprintln!("{}: not measured: {e}", lb_test_name(tg)),
    }
    println!("{RATE_DEFINITION}");
    println!("{LB_RATE_DEFINITION}");
    println!("prefill groups: {}", bfi_core::prefill_groups());
    for line in bfi_core::decode_step_report() {
        println!("{line}");
    }
    if let Some(line) = r.shortfall {
        println!("{line}");
    }
    for (test, read) in [(format!("pp{pp}"), pp_read), (format!("tg{tg}"), tg_read)] {
        if let Some(read) = read {
            println!("{}", read.line(&test));
            if let Some(line) = read.decode_line(&test) {
                println!("{line}");
            }
        }
    }
    println!("{}", peak_memory_line());

    if let Some(spec) = lookup {
        let prompts = [copy_heavy_prompt()];
        let label = format!("spec-lookup k={}", spec.draft_len);
        compare(&mut engine, &prompts, tg, &row, &label, |e, on| {
            e.set_spec_lookup(on.then_some(spec))
        })?;
    }
    if engine.has_draft_model() && draft_len == 0 {
        eprintln!("draft model loaded with --draft-len 0: the draft comparison is skipped");
    } else if engine.has_draft_model() {
        let prompts = ordinary_prompts(engine.tokenizer().model_chat_template());
        let label = format!("draft-model k={draft_len}");
        compare(&mut engine, &prompts, tg, &row, &label, |e, on| {
            e.set_draft_len(if on { draft_len } else { 0 })
        })?;
    }
    Ok(())
}

struct Row {
    model: String,
    size: String,
    /// The backend the engine runs on.
    backend: String,
}

impl Row {
    fn line(&self, test: &str, ts: f64) -> String {
        format!("| {} | {} | {} | {test} | {ts:.2} |", self.model, self.size, self.backend)
    }

    fn print(&self, test: &str, ts: f64) {
        println!("{}", self.line(test, ts));
    }
}

/// The test column of the llama-bench-method tg row: `tg128 (llama-bench method)`.
fn lb_test_name(tg: usize) -> String {
    format!("tg{tg} (llama-bench method)")
}

/// Printed under the table: how the `(llama-bench method)` row is timed (no `|`).
/// llama-bench's tg test clears the memory (KV cache), then decodes n_gen one-token batches,
/// feeding the same token every step (BOS when the model adds one, else a random id), with
/// no sampling, and times the whole loop.
const LB_RATE_DEFINITION: &str = "llama-bench method: tg (llama-bench method) = N one-token forwards from an empty KV cache, \
     the same token (BOS) at each next position, no prefill, no sampling, no detokenize; N / seconds of the whole loop";

/// Names a short `tg` run, so its rate is not read as one over `requested` tokens. The
/// line has no `|`, so it is never taken for a table row.
fn shortfall_line(requested: usize, generated: usize) -> Option<String> {
    (generated < requested).then(|| {
        let forwards = decode_forwards(generated);
        format!("tg{requested}: generated {generated} of {requested} requested tokens (stopped early); its t/s is over the {forwards} forwarded")
    })
}

/// Printed under the table: what the two rows divide (no `|`, so never a table row).
const RATE_DEFINITION: &str = "rates: pp = prompt tokens the engine read / seconds from the call to the first token chosen; \
     tg = generated tokens / seconds from the first token chosen to the last token's forward (each token forwarded once; \
     no prefill, cache insert or detokenize). Unlike llama-bench tg, the window also holds N-1 greedy picks over the vocab \
     (tokens 2..N; token 1 is picked before it starts) and decoding starts a few prompt tokens deep in the KV cache; \
     llama-bench decodes from an empty cache without sampling";

struct Rates {
    pp_ts: f64,
    tg_ts: f64,
    shortfall: Option<String>,
}

/// pp and tg from the one clock's timings: pp over the prompt tokens actually read (BOS
/// included, truncation honoured), tg over the forwards actually inside the decode window,
/// never over the counts asked for (`requested` only names a short run).
fn rates(pp: &GenerationTiming, tg: &GenerationTiming, requested: usize) -> Rates {
    Rates {
        pp_ts: pp.prefill_tokens_per_sec(),
        tg_ts: tg.decode_tokens_per_sec(),
        shortfall: shortfall_line(requested, tg.generated),
    }
}

fn greedy(n: usize) -> SampleParams {
    SampleParams { max_tokens: n as u32, temperature: 0.0, ..SampleParams::default() }
}

/// A prompt whose answer copies its input — where prompt lookup pays off.
fn copy_heavy_prompt() -> String {
    let mut code = String::new();
    for i in 0..12 {
        code.push_str(&format!(
            "fn handler_{i}(req: &Request) -> Result<Response> {{\n    let body = parse_body(req)?;\n    validate(&body)?;\n    Ok(Response::json(&body))\n}}\n\n"
        ));
    }
    format!("{code}Repeat the code above exactly, unchanged:\n\n{code}")
}

/// Coding questions in the model's chat template: no copying, so a draft model has to
/// earn its tokens. `/no_think` is Qwen3's switch for an answer without a reasoning block.
fn ordinary_prompts<'a>(template: impl Into<ChatTemplate<'a>>) -> Vec<String> {
    let template = template.into();
    [
        "Write a Rust function that parses a semantic version string like 1.2.3 into a struct.",
        "Explain the difference between a mutex and a read-write lock, with a short example.",
        "Write a Python function that merges two sorted lists into one sorted list.",
    ]
    .iter()
    .map(|q| render_prompt(template, &[ChatMessage { role: "user".into(), content: format!("{q} /no_think") }]))
    .collect()
}

/// `tg` greedy tokens per prompt with speculation off, then on (`toggle`), decode time
/// only: each prompt is primed first (target prefix cache, and the draft's sequence), so
/// neither run pays the prefill.
fn compare(
    engine: &mut Engine,
    prompts: &[String],
    tg: usize,
    row: &Row,
    label: &str,
    toggle: impl Fn(&mut Engine, bool) -> Result<()>,
) -> Result<()> {
    let (mut plain_n, mut plain_s, mut fast_n, mut fast_s) = (0usize, 0.0f64, 0usize, 0.0f64);
    let mut identical = true;
    engine.reset_spec_stats();
    for prompt in prompts {
        toggle(engine, true)?;
        let _ = engine.generate(prompt, greedy(2))?;
        toggle(engine, false)?;
        let plain = timed_generate(engine, prompt, greedy(tg))?;
        plain_n += plain.timing.window_forwards();
        plain_s += plain.timing.decode_secs;
        toggle(engine, true)?;
        let before = engine.spec_stats();
        let fast = timed_generate(engine, prompt, greedy(tg))?;
        fast_n += fast.timing.window_forwards();
        fast_s += fast.timing.decode_secs;
        identical &= plain.text == fast.text;
        let after = engine.spec_stats();
        let head: String = prompt.chars().take(40).collect();
        eprintln!("{label}: prompt {head:?}… accepted {}/{}", after.accepted - before.accepted, after.drafted - before.drafted);
    }
    toggle(engine, false)?;
    let plain_ts = tokens_per_sec(plain_n, plain_s);
    let fast_ts = tokens_per_sec(fast_n, fast_s);
    row.print(&format!("tg{tg} decode x{} (plain)", prompts.len()), plain_ts);
    row.print(&format!("tg{tg} decode x{} ({label})", prompts.len()), fast_ts);
    let st = engine.spec_stats();
    println!(
        "{label}: {:.2}x, acceptance {:.1}% ({}/{} drafted over {} verify passes, priming included), greedy output {}",
        fast_ts / plain_ts.max(1e-9),
        st.acceptance() * 100.0,
        st.accepted,
        st.drafted,
        st.verify_passes,
        if identical { "identical" } else { "DIFFERS" }
    );
    println!("{label}: {}", phase_line(&st, 1.0 / plain_ts.max(1e-9)));
    Ok(())
}

/// Where the time goes: per verify pass, the target's `forward_each` (also in plain
/// decode steps of `plain_step_s` seconds), judging and rollback; per proposal (empty
/// ones included, which no pass follows), the proposing.
fn phase_line(st: &SpecStats, plain_step_s: f64) -> String {
    let per = |ns: u64, n: u64| ns as f64 / n.max(1) as f64 / 1e6;
    let pass = |ns: u64| per(ns, st.verify_passes);
    let total = pass(st.verify_ns) + pass(st.judge_ns) + pass(st.rollback_ns);
    format!(
        "per verify pass {total:.2} ms = forward_each {:.2} ({:.2} plain steps) + judge {:.2} + rollback {:.2}; per proposal {:.2} ms ({} proposals, {} verify passes)",
        pass(st.verify_ns),
        pass(st.verify_ns) / 1e3 / plain_step_s.max(1e-12),
        pass(st.judge_ns),
        pass(st.rollback_ns),
        per(st.propose_ns, st.proposals),
        st.proposals,
        st.verify_passes,
    )
}

/// The toy file that `bfi-engine` tests its engines on.
#[cfg(test)]
#[path = "../../bfi-engine/tests/toy/mod.rs"]
mod toy;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_speculation_the_engine_refuses_is_an_error_not_a_panic() {
        // regression: `bfi bench --spec-lookup` panicked where the lookup cannot be turned on.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("toy.gguf");
        std::fs::write(&file, toy::gguf()).unwrap();
        let mut engine = Engine::load(&file).unwrap();
        let row = Row { model: "toy".into(), size: "1 MiB".into(), backend: "cpu".into() };
        let refused = compare(&mut engine, &["hi".into()], 2, &row, "spec-lookup", |_, _| anyhow::bail!("no batched verify"));
        assert_eq!(refused.unwrap_err().to_string(), "no batched verify");
    }

    #[test]
    fn regression_metrics_json_refuses_a_comparison_it_would_not_print() {
        // regression: the lookup was dropped without a word.
        check_metrics_json(&EngineFlags::default()).unwrap();
        for (flags, mode) in [
            (EngineFlags { spec_lookup: true, ..EngineFlags::default() }, "--spec-lookup"),
            (EngineFlags { draft_model: Some("d.gguf".into()), ..EngineFlags::default() }, "--draft-model"),
        ] {
            // The model is never looked up: the flags are refused first.
            let refused = run("no such model", 1, 1, &flags, true).unwrap_err().to_string();
            assert!(refused.contains("--metrics-json") && refused.contains(mode), "{refused}");
        }
    }

    #[test]
    fn ordinary_prompts_are_distinct_chat_turns_in_the_template() {
        let chatml = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}\
                      {% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        let prompts = ordinary_prompts(Some(chatml));
        assert_eq!(prompts.len(), 3);
        for p in &prompts {
            assert!(p.starts_with("<|im_start|>user\n"), "{p}");
            assert!(p.ends_with("<|im_start|>assistant\n"), "{p}");
            assert!(p.contains("/no_think"));
        }
        assert_ne!(prompts[0], prompts[1]);
        assert!(ordinary_prompts(None).iter().all(|p| !p.contains("<|im_start|>")), "no template, no ChatML");
    }

    #[test]
    fn the_phase_line_is_per_pass_and_counts_forward_each_in_plain_steps() {
        let ms = 1_000_000;
        let st = SpecStats { verify_passes: 2, proposals: 2, propose_ns: 8 * ms, verify_ns: 40 * ms, judge_ns: 2 * ms, rollback_ns: 0, ..SpecStats::default() };
        let line = phase_line(&st, 0.010);
        assert_eq!(
            line,
            "per verify pass 21.00 ms = forward_each 20.00 (2.00 plain steps) + judge 1.00 + rollback 0.00; per proposal 4.00 ms (2 proposals, 2 verify passes)"
        );
    }

    #[test]
    fn regression_the_propose_time_is_per_proposal_not_per_verify_pass() {
        let ms = 1_000_000;
        // Four proposals, two of which drafted nothing, so only two verify passes.
        let st = SpecStats { verify_passes: 2, proposals: 4, propose_ns: 8 * ms, verify_ns: 40 * ms, ..SpecStats::default() };
        let line = phase_line(&st, 0.010);
        assert!(line.starts_with("per verify pass 20.00 ms = forward_each 20.00"), "{line}");
        assert!(line.ends_with("; per proposal 2.00 ms (4 proposals, 2 verify passes)"), "{line}");
    }

    /// A timing as the one clock reports it: first token after `prefill_secs`, a decode
    /// window of `decode_secs`.
    fn timing(prompt_tokens: usize, generated: usize, prefill_secs: f64, decode_secs: f64) -> GenerationTiming {
        GenerationTiming {
            prompt_tokens,
            generated,
            first_token_ms: (generated > 0).then_some(prefill_secs * 1e3),
            decode_secs,
            total_secs: prefill_secs + decode_secs,
            cache_hit: false,
            unforwarded: 0,
        }
    }

    #[test]
    fn regression_the_tg_rate_divides_by_the_tokens_actually_decoded_not_the_count_requested() {
        let line = shortfall_line(128, 32).expect("a short run is reported");
        assert!(line.contains("generated 32 of 128 requested tokens"), "{line}");
        assert!(!line.contains('|'), "never parsed as a table row: {line}");
        assert_eq!(shortfall_line(128, 128), None, "a full run prints no extra line");
    }

    #[test]
    fn regression_bench_rates_are_the_one_clocks_rates_over_the_counts_the_engine_reports() {
        // pp512 read 513 prompt tokens (BOS) in 1 s; tg128 stopped after 33 tokens, all 33
        // forwarded inside the 0.5 s decode window.
        let tg = timing(4, 33, 0.01, 0.5);
        let r = rates(&timing(513, 1, 1.0, 0.0), &tg, 128);
        assert!((r.pp_ts - 513.0).abs() < 1e-9, "pp over the prompt tokens read, not the 512 asked for: {}", r.pp_ts);
        assert_eq!(r.tg_ts, 66.0, "tg over the 33 forwarded, not 128 / 0.5 = 256");
        assert_eq!(r.tg_ts, tg.decode_tokens_per_sec(), "the same number --metrics-json prints as decodeTokensPerSec");
        assert!(r.shortfall.expect("a short run is named").contains("generated 33 of 128 requested tokens"));

        let full = rates(&timing(512, 1, 2.0, 0.0), &timing(4, 128, 0.01, 1.28), 128);
        assert!((full.tg_ts - 100.0).abs() < 1e-9, "{}", full.tg_ts);
        assert!(full.shortfall.is_none());
        let one = rates(&timing(4, 1, 1.0, 0.0), &timing(4, 1, 0.01, 0.0), 128);
        assert_eq!(one.tg_ts, 0.0, "an empty window is no rate, not 1 / 1e-9");
        assert!(!RATE_DEFINITION.contains('|'), "the definition line is never parsed as a table row");
        assert!(RATE_DEFINITION.contains("generated tokens / seconds from the first token chosen to the last token's forward"));
    }

    #[test]
    fn the_llama_bench_method_row_is_its_own_table_row_named_for_the_method() {
        assert_eq!(lb_test_name(128), "tg128 (llama-bench method)");
        let row = Row { model: "m.gguf".into(), size: "1 MiB".into(), backend: "cpu".into() };
        let line = row.line(&lb_test_name(128), 71.456);
        assert!(line.starts_with("| m.gguf | 1 MiB | "), "{line}");
        assert!(line.ends_with("| tg128 (llama-bench method) | 71.46 |"), "{line}");
        // The engine-path row keeps its plain name, so engines-bench.mjs's tg128 match is unchanged.
        assert!(row.line("tg128", 25.17).ends_with("| tg128 | 25.17 |"));
        assert!(!LB_RATE_DEFINITION.contains('|'), "the definition line is never parsed as a table row");
        assert_eq!(tokens_per_sec(128, 2.0), 64.0);
    }

    #[test]
    fn copy_heavy_prompt_repeats_its_code_verbatim() {
        let p = copy_heavy_prompt();
        let (code, rest) = p.split_once("Repeat the code above exactly, unchanged:\n\n").expect("instruction");
        assert_eq!(rest, code, "the answer to copy is the code itself");
        assert_eq!(code.matches("fn handler_").count(), 12);
    }
}
