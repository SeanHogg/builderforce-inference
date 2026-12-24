//! `bfi bench`: llama-bench style pp/tg, plus plain-vs-speculative decode comparisons
//! (prompt lookup on a copy-heavy prompt, a draft model on ordinary prompts).

use std::ops::ControlFlow;
use std::time::Instant;

use anyhow::{Context, Result};
use bfi_runtime::{render_prompt, ChatMessage, Engine, EngineOptions, SampleParams, SpecStats};

use crate::cli::EngineFlags;
use crate::commands::{engine_options, resolve_local_model};
use crate::fit::device_label;
use crate::store::format_bytes;

pub fn run(model: &str, pp: usize, tg: usize, flags: &EngineFlags) -> Result<()> {
    let path = resolve_local_model(model)?;
    let opts = engine_options(flags);
    let lookup = opts.spec_lookup;
    // pp/tg are measured with plain decode; the speculative modes are compared below.
    let mut engine = Engine::load_with(&path, EngineOptions { spec_lookup: None, ..opts })
        .with_context(|| format!("load {}", path.display()))?;
    let draft_len = flags.draft_len;
    engine.set_draft_len(0)?;
    let prompt: String = "The ".repeat(pp.max(1));

    let pp_run = timed_generation(&mut engine, &prompt, 1)?;
    let tg_run = timed_generation(&mut engine, "Hi", tg)?;
    let r = rates(&Measured {
        prompt_tokens: pp_run.prompt_tokens,
        prefill_secs: pp_run.prefill_secs,
        requested: tg,
        generated: tg_run.generated,
        decode_secs: tg_run.decode_secs,
    });

    let row = Row { model: path.display().to_string(), size: format_bytes(path.metadata().map(|m| m.len()).unwrap_or(0)) };
    println!("| model | size | backend | test | t/s |");
    row.print(&format!("pp{pp}"), r.pp_ts);
    row.print(&format!("tg{tg}"), r.tg_ts);
    println!("{RATE_DEFINITION}");
    if let Some(line) = r.shortfall {
        println!("{line}");
    }

    if let Some(spec) = lookup {
        let prompts = [copy_heavy_prompt()];
        let label = format!("spec-lookup k={}", spec.draft_len);
        compare(&mut engine, &prompts, tg, &row, &label, |e, on| {
            e.set_spec_lookup(on.then_some(spec)).expect("no draft model beside prompt lookup")
        })?;
    }
    if engine.has_draft_model() && draft_len == 0 {
        eprintln!("draft model loaded with --draft-len 0: the draft comparison is skipped");
    } else if engine.has_draft_model() {
        let prompts = ordinary_prompts(engine.chat_template());
        let label = format!("draft-model k={draft_len}");
        compare(&mut engine, &prompts, tg, &row, &label, |e, on| {
            e.set_draft_len(if on { draft_len } else { 0 }).expect("draft model is loaded")
        })?;
    }
    Ok(())
}

struct Row {
    model: String,
    size: String,
}

impl Row {
    fn print(&self, test: &str, ts: f64) {
        println!("| {} | {} | {} | {test} | {ts:.2} |", self.model, self.size, device_label());
    }
}

/// Tokens per second over `secs`, counting the tokens actually decoded and timed, never
/// the count asked for: a generation can stop early (EOS, a stop token).
fn tokens_per_sec(tokens: usize, secs: f64) -> f64 {
    tokens as f64 / secs.max(1e-9)
}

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

/// What the pp and tg runs reported: the engine's own token counts and the two windows.
struct Measured {
    prompt_tokens: usize,
    prefill_secs: f64,
    requested: usize,
    generated: usize,
    decode_secs: f64,
}

struct Rates {
    pp_ts: f64,
    tg_ts: f64,
    shortfall: Option<String>,
}

/// pp over the prompt tokens actually read (BOS included, truncation honoured), tg over the
/// forwards actually inside the decode window, never over the counts asked for.
fn rates(m: &Measured) -> Rates {
    Rates {
        pp_ts: tokens_per_sec(m.prompt_tokens, m.prefill_secs),
        tg_ts: tokens_per_sec(decode_forwards(m.generated), m.decode_secs),
        shortfall: shortfall_line(m.requested, m.generated),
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
fn ordinary_prompts(template: Option<&str>) -> Vec<String> {
    [
        "Write a Rust function that parses a semantic version string like 1.2.3 into a struct.",
        "Explain the difference between a mutex and a read-write lock, with a short example.",
        "Write a Python function that merges two sorted lists into one sorted list.",
    ]
    .iter()
    .map(|q| render_prompt(template, &[ChatMessage { role: "user".into(), content: format!("{q} /no_think") }]))
    .collect()
}

/// One timed greedy generation of up to `n` tokens: the engine's token counts, the prefill
/// window (call → first token chosen) and the decode window (first token chosen → last
/// token reported). The one timer behind pp, tg and the speculative comparisons.
///
/// The engine reports the first token before forwarding it and every later token after its
/// forward (`Engine::generate_stream`), so the decode window holds the forwards of all
/// `generated` tokens and ends with the last one: the prefix-cache insert and the
/// detokenize after the loop, and the pick of a closing EOS, fall outside it.
struct Timed {
    text: String,
    prompt_tokens: usize,
    generated: usize,
    prefill_secs: f64,
    decode_secs: f64,
}

fn timed_generation(engine: &mut Engine, prompt: &str, n: usize) -> Result<Timed> {
    let t0 = Instant::now();
    let (mut first, mut last) = (None, None);
    let text = engine.generate_stream(prompt, greedy(n), |_| {
        let now = Instant::now();
        first.get_or_insert(now);
        last = Some(now);
        ControlFlow::Continue(())
    })?;
    let end = Instant::now();
    Ok(Timed {
        text,
        prompt_tokens: engine.last_prompt_tokens(),
        generated: engine.last_generated_tokens(),
        prefill_secs: first.unwrap_or(end).duration_since(t0).as_secs_f64(),
        decode_secs: match (first, last) {
            (Some(a), Some(b)) => b.duration_since(a).as_secs_f64(),
            _ => 0.0,
        },
    })
}

/// Forwards inside the decode window of a `generated`-token run: all of them once a second
/// token closes the window, none when one token (or none) came out and the window is empty.
fn decode_forwards(generated: usize) -> usize {
    if generated >= 2 { generated } else { 0 }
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
    toggle: impl Fn(&mut Engine, bool),
) -> Result<()> {
    let (mut plain_n, mut plain_s, mut fast_n, mut fast_s) = (0usize, 0.0f64, 0usize, 0.0f64);
    let mut identical = true;
    engine.reset_spec_stats();
    for prompt in prompts {
        toggle(engine, true);
        let _ = engine.generate(prompt, greedy(2))?;
        toggle(engine, false);
        let plain = timed_generation(engine, prompt, tg)?;
        plain_n += decode_forwards(plain.generated);
        plain_s += plain.decode_secs;
        toggle(engine, true);
        let before = engine.spec_stats();
        let fast = timed_generation(engine, prompt, tg)?;
        fast_n += decode_forwards(fast.generated);
        fast_s += fast.decode_secs;
        identical &= plain.text == fast.text;
        let after = engine.spec_stats();
        let head: String = prompt.chars().take(40).collect();
        eprintln!("{label}: prompt {head:?}… accepted {}/{}", after.accepted - before.accepted, after.drafted - before.drafted);
    }
    toggle(engine, false);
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

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn regression_the_tg_rate_divides_by_the_tokens_actually_decoded_not_the_count_requested() {
        // 32 of 128 requested tokens came out in 0.5 s: 64 t/s, not 256.
        assert_eq!(tokens_per_sec(32, 0.5), 64.0);
        let line = shortfall_line(128, 32).expect("a short run is reported");
        assert!(line.contains("generated 32 of 128 requested tokens"), "{line}");
        assert!(!line.contains('|'), "never parsed as a table row: {line}");
        assert_eq!(shortfall_line(128, 128), None, "a full run prints no extra line");
    }

    #[test]
    fn regression_bench_rates_use_the_counts_the_engine_reports_not_the_counts_requested() {
        // pp512 read 513 prompt tokens (BOS) in 1 s; tg128 stopped after 33 tokens, all 33
        // forwarded inside the 0.5 s decode window.
        let r = rates(&Measured { prompt_tokens: 513, prefill_secs: 1.0, requested: 128, generated: 33, decode_secs: 0.5 });
        assert_eq!(r.pp_ts, 513.0, "pp over the prompt tokens read, not the 512 asked for");
        assert_eq!(r.tg_ts, 66.0, "tg over the 33 forwarded, not 128 / 0.5 = 256");
        assert!(r.shortfall.expect("a short run is named").contains("generated 33 of 128 requested tokens"));

        let full = rates(&Measured { prompt_tokens: 512, prefill_secs: 2.0, requested: 128, generated: 128, decode_secs: 1.28 });
        assert!((full.tg_ts - 100.0).abs() < 1e-9, "{}", full.tg_ts);
        assert!(full.shortfall.is_none());
        assert!(!RATE_DEFINITION.contains('|'), "the definition line is never parsed as a table row");
    }

    #[test]
    fn regression_tg_divides_by_every_forward_in_the_window_not_generated_minus_one() {
        // The window runs from the first token chosen (before its forward) to the last
        // token reported (after its forward): all `generated` forwards are inside it.
        assert_eq!(decode_forwards(128), 128);
        assert_eq!(decode_forwards(2), 2);
        // One token: reported before its forward, so the window is empty and holds none.
        assert_eq!(decode_forwards(1), 0);
        assert_eq!(decode_forwards(0), 0);
        let one = rates(&Measured { prompt_tokens: 4, prefill_secs: 1.0, requested: 128, generated: 1, decode_secs: 0.0 });
        assert_eq!(one.tg_ts, 0.0, "an empty window is no rate, not 1 / 1e-9");
        let full = rates(&Measured { prompt_tokens: 4, prefill_secs: 1.0, requested: 128, generated: 128, decode_secs: 1.0 });
        assert_eq!(full.tg_ts, 128.0, "127 / window would understate it by 1/128");
        assert!(RATE_DEFINITION.contains("generated tokens / seconds from the first token chosen to the last token's forward"));
    }

    #[test]
    fn copy_heavy_prompt_repeats_its_code_verbatim() {
        let p = copy_heavy_prompt();
        let (code, rest) = p.split_once("Repeat the code above exactly, unchanged:\n\n").expect("instruction");
        assert_eq!(rest, code, "the answer to copy is the code itself");
        assert_eq!(code.matches("fn handler_").count(), 12);
    }
}
