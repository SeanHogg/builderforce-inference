//! AI-15 workload features on real GGUFs (ignored without weights):
//!
//! - draft-model speculative greedy decode equals plain greedy decode, token for token;
//! - a prompt resumed from the prefix cache gives the same logits and tokens as the same
//!   prompt run cold.
//!
//! ```sh
//! BFI_SPEC_TARGET=/path/Qwen3-4B-Q4_K_M.gguf BFI_SPEC_DRAFT=/path/Qwen3-0.6B-Q4_K_M.gguf \
//!   cargo test --release -p bfi-runtime --test workload_live -- --ignored --nocapture
//! ```

use std::path::PathBuf;

use bfi_runtime::{Engine, EngineOptions, SampleParams, SpecDraft};

fn env_path(key: &str) -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var(key).ok()?);
    p.is_file().then_some(p)
}

const PROMPTS: [&str; 5] = [
    "fn fib(n: u32) -> u32 {",
    "The capital of France is",
    "Explain what a mutex is in one sentence.",
    "<|im_start|>user\nWrite a Rust function that reverses a string.<|im_end|>\n<|im_start|>assistant\n",
    "List three prime numbers greater than 50.",
];

fn greedy(n: u32) -> SampleParams {
    SampleParams { max_tokens: n, temperature: 0.0, top_k: 0, top_p: 1.0, ..SampleParams::default() }
}

fn ids(e: &mut Engine, prompt: &str, n: u32) -> Vec<u32> {
    e.generate_greedy_trace(prompt, n).expect("generate").token_ids
}

#[test]
#[ignore = "needs BFI_SPEC_TARGET and BFI_SPEC_DRAFT GGUFs"]
fn draft_speculative_greedy_equals_plain_greedy_on_real_models() {
    let (Some(target), Some(draft)) = (env_path("BFI_SPEC_TARGET"), env_path("BFI_SPEC_DRAFT")) else {
        eprintln!("skip: set BFI_SPEC_TARGET and BFI_SPEC_DRAFT");
        return;
    };
    // No prefix cache: both runs prefill the prompt the same way.
    let opts = EngineOptions {
        spec_draft: Some(SpecDraft { path: draft, draft_len: 4 }),
        prefix_cache_bytes: 0,
        ..EngineOptions::default()
    };
    let mut e = Engine::load_with(&target, opts).expect("load target + draft");
    for prompt in PROMPTS {
        e.set_draft_len(0).unwrap();
        let plain = ids(&mut e, prompt, 48);
        e.set_draft_len(4).unwrap();
        e.reset_spec_stats();
        let fast = ids(&mut e, prompt, 48);
        let st = e.spec_stats();
        eprintln!("{prompt:?}: {} tokens, acceptance {:.1}% ({}/{})", plain.len(), st.acceptance() * 100.0, st.accepted, st.drafted);
        assert_eq!(fast, plain, "prompt {prompt:?}: speculative greedy diverged from plain greedy");
        assert!(st.verify_passes > 0);
    }
}

#[test]
#[ignore = "needs a BFI_SPEC_TARGET (or BFI_GOLDEN_GGUF) GGUF"]
fn prefix_reuse_gives_the_same_logits_as_a_cold_prompt() {
    let Some(model) = env_path("BFI_SPEC_TARGET").or_else(|| env_path("BFI_GOLDEN_GGUF")) else {
        eprintln!("skip: set BFI_SPEC_TARGET or BFI_GOLDEN_GGUF");
        return;
    };
    let shared: String = (0..40).map(|i| format!("fn handler_{i}(req: &Request) -> Response {{ route(req, {i}) }}\n")).collect();
    let turn1 = format!("{shared}User: summarise handler_3.\nAssistant:");
    let turn2 = format!("{shared}User: which handler routes to 17?\nAssistant:");

    let mut warm = Engine::load(&model).expect("load");
    let _ = warm.generate(&turn1, greedy(4)).unwrap();
    let before = warm.forwarded_tokens();
    let reused = warm.generate_greedy_trace(&turn2, 16).unwrap();
    let forwarded = warm.forwarded_tokens() - before;

    let mut cold = Engine::load_with(&model, EngineOptions { prefix_cache_bytes: 0, ..EngineOptions::default() }).unwrap();
    let fresh = cold.generate_greedy_trace(&turn2, 16).unwrap();
    let prompt_len = cold.tokenizer().encode(&turn2, true).unwrap().len() as u64;

    let max_diff = reused.last_logits.iter().zip(&fresh.last_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("turn2: {prompt_len} prompt tokens, {forwarded} forwarded with reuse; max |logit diff| {max_diff:e}");
    assert!(forwarded < prompt_len / 4, "the shared prefix must be served from the cache ({forwarded} of {prompt_len})");
    assert_eq!(reused.token_ids, fresh.token_ids, "reuse changed the greedy tokens");
    // Exact equality holds only because the CPU GEMM computes each output row the same way
    // whatever the batch size (reuse forwards a short suffix, cold the whole prompt). A
    // kernel whose numerics depend on the batch (split-K, a different tile for small t)
    // would make this a tolerance check, with the greedy-token assert above still exact.
    assert_eq!(max_diff, 0.0, "reuse must give bit-identical logits (batch-size-independent GEMM numerics)");
}
