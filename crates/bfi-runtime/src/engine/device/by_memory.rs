//! A load on a host-tensor backend, its experts in memory or read from disk
//! ([`crate::expert_memory::choice`]).

use std::sync::Arc;

use anyhow::Result;
use bfi_core::Backend;
use bfi_gguf::GgufFile;
use bfi_models::{ExpertBudget, ExpertSizes, LoraAdapter};

use super::{host, Placed, Placement};
use crate::engine::EngineOptions;
use crate::expert_memory::choice::{choose, Choice, Place};
use crate::expert_memory::limits::available_later;
use crate::expert_memory::{Conversation, Experts};

/// [`host`], but a model whose experts do not fit in memory reads them from `file`.
pub(super) fn host_by_memory(
    file: &GgufFile,
    backend: Arc<dyn Backend>,
    adapter: Option<&LoraAdapter>,
    options: &EngineOptions,
) -> Result<Placed> {
    // No model with experts takes an adapter: that load says so.
    let choice = if adapter.is_none() { choose(file.header(), options)? } else { None };
    let Some(Choice { sizes, place, growth, keep_free }) = choice else { return host(file, backend, adapter) };
    let mut placed = with_experts(file, backend, &sizes, place, keep_free)?;
    if let (Some(growth), Some(Experts::Paged { stats, .. })) = (growth, &placed.placement.experts) {
        placed.placement.conversation = Some(Conversation {
            stats: Arc::clone(stats),
            growth,
            #[cfg(test)]
            asked: Default::default(),
        });
    }
    Ok(placed)
}

/// `keep_free`: what experts on disk leave to other programs, of a budget that `auto` chose.
fn with_experts(
    file: &GgufFile,
    backend: Arc<dyn Backend>,
    sizes: &ExpertSizes,
    place: Place,
    keep_free: Option<u64>,
) -> Result<Placed> {
    let file_bytes = sizes.total_bytes;
    let (mut placed, experts) = match place {
        Place::Memory => (host(file, backend, None)?, Experts::Resident { file_bytes, token_bytes: sizes.token_bytes }),
        Place::Disk(bytes) => {
            let budget = ExpertBudget::new(bytes, keep_free, available_later());
            let (model, stats) = bfi_models::load_model_paged(file, Arc::clone(&backend), budget)?;
            let placement = Placement::host(backend.name());
            let experts = Experts::Paged { file_bytes, memory_bytes: sizes.memory_bytes, stats };
            (Placed { model, extra_bytes: 0, placement, backend: Some(backend) }, experts)
        }
    };
    placed.placement.experts = Some(experts);
    Ok(placed)
}

#[cfg(test)]
mod tests {
    use bfi_core::CpuBackend;

    use super::*;
    use crate::engine::Engine;
    use crate::fit::header_fixture::moe_gguf;

    #[test]
    fn a_load_reads_its_experts_from_where_they_were_put_and_says_where() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("moe.gguf");
        std::fs::write(&path, moe_gguf()).unwrap();
        let file = GgufFile::open(&path).unwrap();
        let sizes = ExpertSizes::of(file.header()).unwrap().unwrap();
        let run = |place| {
            let placed = with_experts(&file, Arc::new(CpuBackend), &sizes, place, None).unwrap();
            let mut state = placed.model.new_state(4).unwrap();
            let logits = placed.model.forward(&[1], &[0], &mut state).unwrap().values;
            (logits, placed.placement.experts.expect("a model with experts"))
        };
        let (want, resident) = run(Place::Memory);
        let (got, paged) = run(Place::Disk(sizes.min_budget));
        assert_eq!(got, want);
        let all = bfi_models::weight_memory(file.header()).unwrap();
        assert_eq!(resident.weights_held(all), all);
        let Experts::Paged { file_bytes, stats, .. } = &paged else { panic!("{paged:?}") };
        let used = stats.now();
        assert_eq!((*file_bytes, used.bytes_read, used.asked), (sizes.total_bytes, sizes.token_bytes, 2));
        assert_eq!(paged.weights_held(all), all - sizes.total_bytes + used.held_bytes);
    }

    #[test]
    fn a_conversation_longer_than_planned_takes_memory_from_the_experts() {
        let (_file, mut engine) = crate::expert_memory::choice::tests::engine_that_pages();
        let budget = |engine: &Engine| {
            let Some(Experts::Paged { stats, .. }) = engine.experts() else { panic!("{:?}", engine.experts()) };
            stats.now().budget_bytes
        };
        let all = budget(&engine);
        // A token's K and V of 16 values; in the pass that computes it, its row of 32 and what a
        // layer holds beside that. A packed cache (`BFI_KV_TYPE`) adds the token's F32 copy, which
        // stays far below its largest size here.
        let header = bfi_gguf::ModelHeader::from_bytes(&moe_gguf()).unwrap();
        let kv_dtype = bfi_models::kv_cache::kv_dtype();
        let step = bfi_models::step_memory(&header, kv_dtype).unwrap();
        let kv = 2 * bfi_models::kv_cache::row_bytes(kv_dtype, 1, 16);
        // Of K/V there is a row more for every eighth token.
        let takes = |kept: u64, pass: u64| (kept + kept / 8) * kv + kept * step.per_position + pass * (32 * 4 + step.per_token);
        let planned = takes(4096, 4096);
        engine.leave_room(4096, 4096);
        assert_eq!(budget(&engine), all, "what was planned for");
        engine.leave_room(4096 + 8, 4096 + 8);
        assert_eq!(budget(&engine), all - (takes(4096 + 8, 4096 + 8) - planned));
        // More fit when they are of earlier passes: the rows of all but one leave their place.
        let most = (4096..).take_while(|&kept| takes(kept, 1) <= planned).last().unwrap();
        assert!(most > 2 * 4096, "{most}");
        engine.leave_room(most as usize, 1);
        assert_eq!(budget(&engine), all);
        engine.leave_room(most as usize + 8, 1);
        assert_eq!(budget(&engine), all - (takes(most + 8, 1) - planned));
        engine.generate("abc", crate::SampleParams { max_tokens: 2, ..Default::default() }).unwrap();
        assert_eq!(budget(&engine), all, "a short conversation gives it back");
    }

    /// What each pass since the last call said, of an engine whose budget `auto` chose.
    fn asked(engine: &Engine) -> Vec<(usize, usize)> {
        let conversation = engine.placement.conversation.as_ref().expect("a budget that auto chose");
        std::mem::take(&mut *conversation.asked.lock().unwrap())
    }

    #[test]
    fn regression_a_long_prompt_takes_no_more_from_the_experts_than_its_tokens_keep() {
        // regression: all of a prompt was one pass, whose rows came out of the experts' budget.
        let (_file, mut engine) = crate::expert_memory::choice::tests::engine_that_pages();
        let prompt: Vec<u32> = (0..4100).map(|at| at % 8).collect();
        let slot = engine.prefill_beside(prompt.clone(), &crate::SampleParams::default(), false, 5).unwrap();
        assert_eq!(slot.state.n, 4100);
        assert_eq!(asked(&engine), [(5 + 4096, 4096), (5 + 4100, 4)], "beside 5 tokens of another sequence");

        // Whether the model embeds is not the question.
        let _ = engine.embed_ids(&prompt);
        let passes = asked(&engine);
        assert_eq!(passes.last(), Some(&(4100, if engine.model.embeds() { 4 } else { 4100 })));
    }

    #[test]
    fn every_pass_says_what_it_computes_and_what_all_sequences_keep() {
        let (_file, mut engine) = crate::expert_memory::choice::tests::engine_that_pages();
        let params = crate::SampleParams { max_tokens: 2, ..Default::default() };
        engine.generate("abc", params.clone()).unwrap();
        assert_eq!(asked(&engine)[..2], [(3, 3), (4, 1)], "the prompt, then a token");
        engine.generate("abc", params.clone()).unwrap();
        assert_eq!(asked(&engine)[0], (3, 1), "two of the prompt's tokens come from the prefix cache");

        engine.clear_prefix_cache();
        engine.generate_batch(&["a", "bc"], params).unwrap();
        assert_eq!(asked(&engine)[..3], [(1, 1), (3, 2), (5, 1)], "the second prompt beside the first, then both");

        // Whether the model embeds is not the question.
        let _ = engine.embed_ids(&[0, 1]);
        assert_eq!(asked(&engine), [(2, 2)]);
        engine.time_forward_only(3).unwrap();
        assert_eq!(asked(&engine), [(3, 1)]);
    }

    #[test]
    fn a_size_too_small_is_refused_with_the_model_named() {
        let file = GgufFile::from_bytes("moe.gguf", moe_gguf()).unwrap();
        let sizes = ExpertSizes::of(file.header()).unwrap().unwrap();
        let refused = with_experts(&file, Arc::new(CpuBackend), &sizes, Place::Disk(1), None).err().expect("one byte is too few");
        let refused = format!("{refused:#}");
        assert!(refused.contains("moe.gguf") && refused.contains(&format!("need {} bytes", sizes.min_budget)), "{refused}");
    }
}
