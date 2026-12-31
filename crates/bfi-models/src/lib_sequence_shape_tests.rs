//! What a header alone says a sequence keeps ([`crate::sequence_shape`]), against what the
//! sequence of a loaded model keeps, for every family `BfiEngine` streams.

use super::family_tests::{family_toys, toy_meta};
use super::hybrid_fixtures::Hybrid;
use super::moe_fixtures::MoeToy;
use super::*;

/// A small file of every streamed family.
fn toys() -> Vec<(&'static str, Vec<u8>)> {
    let hybrid = Hybrid::quantized(TYPE_Q8_0);
    let (meta, tensors) = crate::mamba::fixture::parts(false);
    let mut toys = vec![
        ("mamba", write_gguf(&meta, &tensors).unwrap()),
        ("qwen3", synthetic_qwen3_two_layer()),
        ("qwen35", write_gguf(&hybrid.meta, &hybrid.tensors).unwrap()),
    ];
    toys.extend([MoeToy::qwen3moe(), MoeToy::glm4moe()].map(|moe| (moe.family.name, write_gguf(&moe.meta, &moe.tensors).unwrap())));
    toys.extend(family_toys().map(|(arch, tensors)| (arch, write_gguf(&toy_meta(arch, 2), &tensors).unwrap())));
    toys
}

#[test]
fn regression_a_header_says_what_a_loaded_sequence_keeps_in_every_family() {
    // regression: the memory plan had its own formula for a recurrent layer, so the load and
    // the plan could differ.
    const TOKENS: usize = 5;
    let toys = toys();
    let mut names: Vec<_> = toys.iter().map(|(arch, _)| *arch).collect();
    let mut streamed = streamed_architectures(StreamBackend::Cpu);
    names.sort_unstable();
    streamed.sort_unstable();
    assert_eq!(names, streamed, "a family without a toy here");

    for (arch, gguf) in toys {
        let (stream, _) = crate::test_fixtures::streamed_whole(&gguf);
        let header = stream.header().unwrap();
        let shape = sequence_shape(header).unwrap();
        let loader = StreamLoader::new(Arc::new(CpuBackend), header).unwrap();
        assert_eq!(loader.sequence_shape(), shape, "{arch}: the streamed load");
        assert_eq!(shape.recurrent_bytes > 0, matches!(arch, "qwen35" | "mamba"), "{arch}");

        let kept = kv_plan::kv_bytes_per_token(&shape.kv, false) * TOKENS as u64 + shape.recurrent_bytes;
        let mut session = crate::test_fixtures::stream_session(&gguf, None, 8).unwrap();
        // More tokens than a causal conv's history holds, so that it is full.
        for token in 0..TOKENS as u32 {
            session.forward(&[token % 4]).unwrap();
        }
        assert_eq!(session.state().snapshot_bytes(TOKENS) as u64, kept, "{arch}: the streamed model's sequence");

        let (_dir, file) = open_bytes(&gguf);
        let model = load_model(&file, Arc::new(CpuBackend)).unwrap();
        let mut state = model.new_state(8).unwrap();
        model.forward(&[0, 1, 2, 3, 0], &[0, 1, 2, 3, 4], &mut state).unwrap();
        assert_eq!(state.snapshot_bytes(TOKENS) as u64, kept, "{arch}: the file load's sequence");
    }
}

#[test]
fn regression_prefill_keeps_the_same_state_and_next_logits_for_every_cpu_family() {
    fn state_bits(session: &Session) -> Vec<Vec<u32>> {
        let host = session.state().host().unwrap();
        host.k.iter().chain(&host.v).chain(host.recurrent.iter().flatten())
            .map(|t| t.as_f32().unwrap().iter().map(|x| x.to_bits()).collect())
            .collect()
    }

    for (arch, gguf) in toys() {
        let load = || crate::test_fixtures::stream_session(&gguf, None, 8).unwrap();
        let (mut scored, mut skipped) = (load(), load());
        // Start from an existing prefix, then append a full group at nonzero positions.
        scored.forward(&[1]).unwrap();
        skipped.forward(&[1]).unwrap();
        let group = [2, 3, 0, 1];
        scored.forward(&group).unwrap();
        skipped.prefill(&group).unwrap();
        assert_eq!(skipped.n_past(), 5, "{arch}");
        assert_eq!(state_bits(&skipped), state_bits(&scored), "{arch}: after prefill");

        // Score the prompt tail and decode one more token.
        for tokens in [&[2, 0][..], &[3]] {
            let bits = |session: &mut Session| {
                session.forward(tokens).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            assert_eq!(bits(&mut skipped), bits(&mut scored), "{arch}: logits");
        }
        assert_eq!(state_bits(&skipped), state_bits(&scored), "{arch}: after decode");
    }
}
