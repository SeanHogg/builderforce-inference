//! M2 greedy 20-prompt corpus vs llama.cpp (Qwen3-0.6B Q4_K_M, `REFERENCE_TOKENS` tokens).
//!
//! CI stays green without weights. Live:
//!
//! ```sh
//! BFI_GOLDEN_GGUF=/path/to/Qwen3-0.6B-Q4_K_M.gguf cargo test --release -p bfi-runtime --test golden_greedy -- --ignored --nocapture
//! ```
//!
//! The reference is llama.cpp's greedy ids, committed in `tests/fixtures/golden_greedy_llama/`
//! (how they were captured: its README). `BFI_LLAMA_IDS=/dir` points at other dumps
//! (`00.ids` … `19.ids`, whitespace-separated ids) for another model. With a GGUF but no
//! reference for a prompt the test FAILS. Optional `BFI_LLAMA_LOGITS=/dir/00.f32` …
//! (little-endian f32 last-token logits) adds a cosine ≥ 0.99 check, and
//! `BFI_DUMP_IDS=/dir` writes bfi's ids per prompt, to compare two builds.
//!
//! Exact parity is NOT expected: bfi and llama.cpp round differently (bfi's integer path
//! quantizes activations like llama.cpp, but not identically), so near-tie tokens
//! diverge. The asserts are a REGRESSION FLOOR set from measurement (2026-12-22, AVX2:
//! 8/20 prompts identical, mean common prefix 23.75 tokens; `BFI_SIMD=scalar`: 9/20, 27.35).

use std::path::{Path, PathBuf};

use bfi_runtime::{Engine, GreedyTrace};

fn golden_gguf_path() -> Option<PathBuf> {
    let p = std::env::var("BFI_GOLDEN_GGUF").ok()?;
    let path = PathBuf::from(p);
    path.is_file().then_some(path)
}

/// Twenty prompts spanning latin, code, CJK, emoji, tool-call XML.
fn prompts() -> [&'static str; 20] {
    [
        "Hello, world.",
        "Explain what a mutex is in one sentence.",
        "fn fib(n: u32) -> u32 {",
        "def greet(name):\n    return f\"hi {name}\"",
        "SELECT count(*) FROM users WHERE active = 1;",
        "你好，请用一句话介绍量子计算。",
        "日本語で自己紹介してください。",
        "한글 테스트: 오늘 날씨는?",
        "Ship it 🚀 then write a haiku.",
        "Emoji soup 😀🎉🔥💯 — continue.",
        "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>",
        "Call search_code for Tokenizer::encode then stop.",
        "The capital of France is",
        "2 + 2 =",
        "Once upon a time in a small village",
        "JSON: {\"ok\": true, \"n\":",
        "Qwen3 system: you are a careful coder.\nUser: fix the off-by-one.",
        "List three prime numbers greater than 50.",
        "Translate to German: the cat sat on the mat.",
        "Write a Rust match on Option<u32>.",
    ]
}

#[test]
fn greedy_prompts_are_twenty_and_mixed() {
    let p = prompts();
    assert_eq!(p.len(), 20);
    assert!(p.iter().any(|s| s.contains("fn fib")));
    assert!(p.iter().any(|s| s.contains('你')));
    assert!(p.iter().any(|s| s.contains('🚀')));
    assert!(p.iter().any(|s| s.contains("<tool_call>")));
}

#[test]
fn golden_greedy_skips_without_env() {
    if golden_gguf_path().is_none() {
        eprintln!("skip: set BFI_GOLDEN_GGUF to a Qwen3-0.6B GGUF to run --ignored");
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..n {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let d = na.sqrt() * nb.sqrt();
    if d == 0.0 {
        0.0
    } else {
        dot / d
    }
}

fn read_f32_le(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0, "{}", path.display());
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_ids(path: &Path) -> Vec<u32> {
    let s =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    s.split(|c: char| !c.is_ascii_digit())
        .filter(|t| !t.is_empty())
        .filter_map(|t| t.parse().ok())
        .collect()
}

/// Greedy tokens per prompt: the committed fixtures' length.
const REFERENCE_TOKENS: u32 = 48;
/// Regression floor: prompts whose whole common length matches the reference.
const MIN_IDENTICAL_PROMPTS: usize = 8;
/// Regression floor: mean length of the prefix shared with the reference.
const MIN_MEAN_COMMON_PREFIX: f32 = 20.0;

fn reference_dir() -> PathBuf {
    std::env::var("BFI_LLAMA_IDS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/golden_greedy_llama")
        })
}

/// Length of the shared prefix of `a` and `b`, and whether it spans the shorter one
/// (bfi stops at end-of-sequence; the reference was captured to a fixed length).
fn common_prefix(a: &[u32], b: &[u32]) -> (usize, bool) {
    let n = a.len().min(b.len());
    let k = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    (k, k == n)
}

#[test]
fn common_prefix_counts_the_shared_run() {
    assert_eq!(common_prefix(&[1, 2, 3], &[1, 2, 4]), (2, false));
    assert_eq!(common_prefix(&[1, 2], &[1, 2, 9]), (2, true));
    assert_eq!(common_prefix(&[7], &[8]), (0, false));
}

#[test]
fn the_committed_reference_covers_every_prompt() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/golden_greedy_llama");
    for i in 0..prompts().len() {
        let ids = read_ids(&dir.join(format!("{i:02}.ids")));
        assert_eq!(ids.len(), REFERENCE_TOKENS as usize, "prompt {i}");
    }
}

#[test]
#[ignore]
fn golden_greedy_twenty_prompts_vs_llama() {
    let Some(path) = golden_gguf_path() else {
        eprintln!("skip: BFI_GOLDEN_GGUF not set");
        return;
    };
    let mut engine = Engine::load(&path).expect("Engine::load");
    let ids_dir = reference_dir();
    let logits_dir = std::env::var("BFI_LLAMA_LOGITS").ok().map(PathBuf::from);
    let dump_dir = std::env::var("BFI_DUMP_IDS").ok().map(PathBuf::from);
    let (mut identical, mut prefix_sum) = (0usize, 0usize);
    for (i, prompt) in prompts().iter().enumerate() {
        let reference = ids_dir.join(format!("{i:02}.ids"));
        assert!(
            reference.is_file(),
            "no llama.cpp reference {} for prompt {i}: a GGUF without a reference proves nothing",
            reference.display()
        );
        let GreedyTrace {
            token_ids,
            last_logits,
            ..
        } = engine
            .generate_greedy_trace(prompt, REFERENCE_TOKENS)
            .unwrap_or_else(|e| panic!("prompt {i}: {e}"));
        if let Some(dir) = dump_dir.as_ref() {
            std::fs::create_dir_all(dir).unwrap();
            let text: Vec<String> = token_ids.iter().map(u32::to_string).collect();
            std::fs::write(dir.join(format!("{i:02}.ids")), text.join("\n") + "\n").unwrap();
        }
        let (k, whole) = common_prefix(&token_ids, &read_ids(&reference));
        eprintln!(
            "prompt {i}: {} tokens, common prefix {k}{}",
            token_ids.len(),
            if whole { " (identical)" } else { "" }
        );
        identical += usize::from(whole);
        prefix_sum += k;
        if let Some(dir) = logits_dir.as_ref() {
            let theirs = read_f32_le(&dir.join(format!("{i:02}.f32")));
            let c = cosine(&last_logits, &theirs);
            assert!(
                c >= 0.99,
                "prompt {i} last-token logits cosine {c} < 0.99 (≤1e-2 drift)"
            );
        }
    }
    let mean = prefix_sum as f32 / prompts().len() as f32;
    eprintln!("vs llama.cpp: identical {identical}/20, mean common prefix {mean:.2} tokens");
    assert!(
        identical >= MIN_IDENTICAL_PROMPTS,
        "identical {identical}/20 < floor {MIN_IDENTICAL_PROMPTS}"
    );
    assert!(
        mean >= MIN_MEAN_COMMON_PREFIX,
        "mean common prefix {mean:.2} < floor {MIN_MEAN_COMMON_PREFIX}"
    );
}
