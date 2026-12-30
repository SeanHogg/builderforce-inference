//! `bfi bench-agent`: the agent-loop workload. Every turn resends one long shared prefix
//! (system prompt + tool schemas + repo context) and a new short user message, the way a
//! coding agent re-sends its context each turn. Time-to-first-token (TTFT) is measured per
//! turn on two engines loaded side by side, interleaved turn by turn so background load
//! hits both alike:
//! - `reuse`: the prefix cache as configured (`--prefix-cache-mb`, default 1 GiB);
//! - `cold`: prefix cache disabled, so every turn prefills the whole prompt.
//!
//! TTFT runs from the call until the first generated token is chosen (prompt processed,
//! first token sampled, before it is forwarded) — what a streaming client would see.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use bfi_runtime::{render_prompt, ChatMessage, ChatTemplate, Engine, EngineOptions, SampleParams};

use crate::cli::EngineFlags;
use crate::store::resolve_local_model;

pub struct AgentBench {
    pub model: String,
    pub prefix_tokens: usize,
    pub turns: usize,
    pub gen: usize,
    pub only: Option<Mode>,
    pub dump_prompts: Option<PathBuf>,
    pub engine: EngineFlags,
}

/// Which engine a turn runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Mode {
    /// The prefix cache as configured.
    Reuse,
    /// No prefix cache: every turn prefills its whole prompt.
    Cold,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Reuse => "reuse",
            Mode::Cold => "cold",
        }
    }
}

/// One measured turn.
#[derive(Debug, Clone, Copy)]
pub struct Turn {
    pub prompt_tokens: usize,
    /// Prompt tokens actually run through the model (the rest came from the cache).
    pub prefilled: u64,
    pub ttft_s: f64,
    pub total_s: f64,
    pub generated: usize,
}

/// The modes are compared only on one device: `BFI_BACKEND=fastest` chooses at each load.
fn check_one_device<'a>(engines: impl IntoIterator<Item = (Mode, &'a str)>) -> Result<()> {
    let mut engines = engines.into_iter();
    let Some((first, device)) = engines.next() else { return Ok(()) };
    if let Some((mode, other)) = engines.find(|(_, other)| *other != device) {
        bail!(
            "{} runs on {device} and {} on {other}, so their times cannot be compared: name one device with BFI_BACKEND",
            first.name(),
            mode.name()
        );
    }
    Ok(())
}

pub fn run(b: AgentBench) -> Result<()> {
    let modes: Vec<Mode> = b.only.map_or_else(|| vec![Mode::Reuse, Mode::Cold], |m| vec![m]);
    let local = resolve_local_model(&b.model)?;
    let path = local.path.clone();
    let opts = local.options(&b.engine);
    // Each engine loads its own draft model (`--draft-model`): a draft keeps the sequence
    // it last followed, so one shared between them would hand the cold engine the reuse
    // engine's draft state and the cold turns would no longer be cold.
    let mut engines = Vec::new();
    for &mode in &modes {
        let o = match mode {
            Mode::Reuse => opts.clone(),
            Mode::Cold => EngineOptions { prefix_cache_bytes: 0, ..opts.clone() },
        };
        let e = Engine::load_with(&path, o).map_err(|e| crate::commands::load_error(&path, e))?;
        crate::commands::report_device(&format!("bfi {}", mode.name()), &e);
        engines.push((mode, e));
    }
    check_one_device(engines.iter().map(|(mode, e)| (*mode, e.device())))?;
    let first = &engines[0].1;
    let tok = first.tokenizer();
    let prefix = shared_prefix(|s| Ok(tok.encode(s, true)?.len()), b.prefix_tokens)?;
    let prompts: Vec<String> = (0..b.turns).map(|i| turn_prompt(tok.model_chat_template(), &prefix, i)).collect();
    if let Some(out) = &b.dump_prompts {
        let json = serde_json::json!({ "gen": b.gen, "prompts": prompts });
        std::fs::write(out, serde_json::to_vec_pretty(&json)?).with_context(|| format!("write {}", out.display()))?;
    }
    // Touch every weight page once so turn 1 of the first mode does not pay the faults.
    for (_, e) in engines.iter_mut() {
        let _ = e.generate("warm up", greedy(2))?;
    }

    println!("| turn | mode | prompt tok | prefilled tok | TTFT ms | turn ms | generated |");
    println!("|---|---|---|---|---|---|---|");
    let mut results: Vec<(Mode, Vec<Turn>)> = modes.iter().map(|&m| (m, Vec::new())).collect();
    for (i, prompt) in prompts.iter().enumerate() {
        for ((mode, engine), (_, turns)) in engines.iter_mut().zip(results.iter_mut()) {
            let t = run_turn(engine, prompt, b.gen)?;
            println!(
                "| {} | {} | {} | {} | {:.1} | {:.1} | {} |",
                i + 1,
                mode.name(),
                t.prompt_tokens,
                t.prefilled,
                t.ttft_s * 1e3,
                t.total_s * 1e3,
                t.generated
            );
            turns.push(t);
        }
    }
    println!();
    println!("| mode | turn-1 TTFT ms | median TTFT turns 2..{n} ms | sum TTFT ms | sum turn ms |", n = b.turns);
    println!("|---|---|---|---|---|");
    for (mode, turns) in &results {
        let s = Summary::of(turns);
        println!(
            "| {} | {:.1} | {:.1} | {:.1} | {:.1} |",
            mode.name(),
            s.first_ttft_s * 1e3,
            s.median_rest_ttft_s * 1e3,
            s.sum_ttft_s * 1e3,
            s.sum_total_s * 1e3
        );
    }
    Ok(())
}

fn greedy(n: usize) -> SampleParams {
    SampleParams { max_tokens: n as u32, temperature: 0.0, ..SampleParams::default() }
}

fn run_turn(engine: &mut Engine, prompt: &str, gen: usize) -> Result<Turn> {
    let prompt_tokens = engine.tokenizer().encode(prompt, true)?.len();
    let before = engine.forwarded_tokens();
    let t0 = Instant::now();
    let mut ttft = None;
    let _ = engine.generate_with_first(prompt, greedy(gen), |_| ttft = Some(t0.elapsed()))?;
    let total_s = t0.elapsed().as_secs_f64();
    Ok(Turn {
        prompt_tokens,
        prefilled: engine.forwarded_tokens() - before,
        ttft_s: ttft.map_or(total_s, |d| d.as_secs_f64()),
        total_s,
        generated: engine.last_generated_tokens(),
    })
}

/// Turn 1, the median of turns 2.., and the sums.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    pub first_ttft_s: f64,
    pub median_rest_ttft_s: f64,
    pub sum_ttft_s: f64,
    pub sum_total_s: f64,
}

impl Summary {
    pub fn of(turns: &[Turn]) -> Self {
        let mut rest: Vec<f64> = turns.iter().skip(1).map(|t| t.ttft_s).collect();
        rest.sort_by(f64::total_cmp);
        let median = match rest.len() {
            0 => 0.0,
            n if n % 2 == 1 => rest[n / 2],
            n => (rest[n / 2 - 1] + rest[n / 2]) / 2.0,
        };
        Self {
            first_ttft_s: turns.first().map_or(0.0, |t| t.ttft_s),
            median_rest_ttft_s: median,
            sum_ttft_s: turns.iter().map(|t| t.ttft_s).sum(),
            sum_total_s: turns.iter().map(|t| t.total_s).sum(),
        }
    }
}

/// A deterministic agent context of at least `tokens` tokens: instructions, tool
/// schemas, then repository code, grown one whole line at a time.
pub fn shared_prefix(count: impl Fn(&str) -> Result<usize>, tokens: usize) -> Result<String> {
    let mut text = String::from(
        "You are a coding agent working in a Rust repository. Use the tools below; \
         answer briefly and cite the function you used.\n\n# Tools\n",
    );
    let mut line = 0usize;
    while count(&text)? < tokens {
        text.push_str(&context_line(line));
        line += 1;
    }
    Ok(text)
}

fn context_line(i: usize) -> String {
    if i < 24 {
        format!(
            "{{\"name\":\"tool_{i}\",\"description\":\"Run step {i} of the build on a path\",\
             \"parameters\":{{\"type\":\"object\",\"properties\":{{\"path\":{{\"type\":\"string\"}},\"depth\":{{\"type\":\"integer\"}}}}}}}}\n"
        )
    } else {
        let k = i - 24;
        format!("pub fn item_{k}(x: u32) -> u32 {{ x.wrapping_mul({}) ^ {} }}\n", k * 31 + 7, k * 13 + 1)
    }
}

/// Turn `i` in the model's chat template: the shared prefix as the system message, a new
/// user question. `/no_think` is Qwen3's switch for an answer without a reasoning block
/// (other models read it as part of the question).
pub fn turn_prompt<'a>(template: impl Into<ChatTemplate<'a>>, prefix: &str, i: usize) -> String {
    let q = format!("Turn {}: what does item_{} return for x = {}? Show the arithmetic.", i + 1, (i * 13) % 40, i + 2);
    let messages = [
        ChatMessage { role: "system".into(), content: prefix.to_string() },
        ChatMessage { role: "user".into(), content: format!("{q} /no_think") },
    ];
    render_prompt(template, &messages)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(ttft_s: f64) -> Turn {
        Turn { prompt_tokens: 10, prefilled: 10, ttft_s, total_s: ttft_s * 2.0, generated: 4 }
    }

    #[test]
    fn regression_modes_on_two_devices_are_not_compared() {
        // regression: only the first engine's device was reported.
        check_one_device([(Mode::Cold, "vulkan")]).unwrap();
        check_one_device([(Mode::Reuse, "cpu"), (Mode::Cold, "cpu")]).unwrap();
        let refused = check_one_device([(Mode::Reuse, "vulkan"), (Mode::Cold, "cpu")]).unwrap_err().to_string();
        assert!(refused.starts_with("reuse runs on vulkan and cold on cpu") && refused.contains("BFI_BACKEND"), "{refused}");
    }

    #[test]
    fn summary_splits_turn_one_from_the_median_of_the_rest() {
        let s = Summary::of(&[turn(9.0), turn(3.0), turn(1.0), turn(2.0)]);
        assert_eq!(s.first_ttft_s, 9.0);
        assert_eq!(s.median_rest_ttft_s, 2.0);
        assert_eq!(s.sum_ttft_s, 15.0);
        assert_eq!(s.sum_total_s, 30.0);
        let even = Summary::of(&[turn(5.0), turn(1.0), turn(3.0)]);
        assert_eq!(even.median_rest_ttft_s, 2.0);
        assert_eq!(Summary::of(&[]).first_ttft_s, 0.0);
    }

    #[test]
    fn turns_share_the_prefix_and_differ_after_it() {
        let chatml = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}\
                      {% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        for template in [Some(chatml), None] {
            let a = turn_prompt(template, "CTX", 0);
            let b = turn_prompt(template, "CTX", 1);
            let head = a.find("CTX").expect("the prefix is in the prompt") + "CTX".len();
            let shared = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
            assert!(shared >= head, "{template:?}: turns share everything up to the prefix's end");
            assert_ne!(a, b);
            assert!(a.contains("/no_think"));
        }
        assert!(turn_prompt(Some(chatml), "CTX", 0).starts_with("<|im_start|>system\nCTX<|im_end|>\n"));
    }

    #[test]
    fn prefix_grows_to_the_requested_size() {
        let count = |s: &str| Ok(s.len() / 4);
        let small = shared_prefix(count, 10).unwrap();
        let big = shared_prefix(count, 2000).unwrap();
        assert!(big.starts_with(&small));
        assert!(big.len() / 4 >= 2000);
        assert!(big.contains("tool_0") && big.contains("pub fn item_"));
    }
}
