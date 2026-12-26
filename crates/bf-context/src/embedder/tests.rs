use super::*;

#[test]
fn the_model_is_what_the_launcher_names_and_nothing_else() {
    assert_eq!(EmbedModel::from_values(None, None), None);
    assert_eq!(EmbedModel::from_values(Some("/m.gguf".into()), None), None);
    assert_eq!(EmbedModel::from_values(None, Some("bonsai-4b-q1_0".into())), None);
    assert_eq!(EmbedModel::from_values(Some("  ".into()), Some("bonsai-4b-q1_0".into())), None);
    assert_eq!(
        EmbedModel::from_values(Some(" /m.gguf ".into()), Some("bonsai-4b-q1_0".into())),
        Some(EmbedModel { gguf: PathBuf::from("/m.gguf"), model_id: "bonsai-4b-q1_0".into() })
    );
}

#[test]
fn with_no_model_the_embedder_is_disabled_and_its_fingerprint_is_empty() {
    let e = LazyEmbedder::new(None);
    assert!(!e.configured());
    assert_eq!(e.state(), EmbedderState::Disabled);
    assert_eq!(e.fingerprint(), "");
    e.warm();
    assert_eq!(e.state(), EmbedderState::Disabled);
    assert!(e.embed(&["x".into()]).unwrap_err().to_string().contains("embedder unavailable"));
}

#[cfg(feature = "embeddings")]
#[test]
fn a_missing_gguf_is_unavailable_with_its_reason_and_an_empty_fingerprint() {
    let e = LazyEmbedder::new(Some(EmbedModel { gguf: PathBuf::from("/definitely/not/here.gguf"), model_id: "bonsai-4b-q1_0".into() }));
    assert!(e.configured());
    assert_eq!(e.state(), EmbedderState::Loading);
    assert_eq!(e.fingerprint(), "");
    e.warm();
    assert_eq!(e.state(), EmbedderState::Unavailable);
    assert!(e.error().is_some());
}

#[cfg(feature = "embeddings")]
#[test]
fn the_fingerprint_is_the_canonical_one_for_the_recipe() {
    let key = fingerprint_of("bonsai-4b-q1_0", bfi_models::EmbedRecipe::GENERAL.revision, 2560);
    assert_eq!(key, "emb1|bfi|bonsai-4b-q1_0|r4|2560|last-token|l2");
    assert_ne!(key, fingerprint_of("bonsai-4b-q1_0", "r2", 2560));
    assert_ne!(key, fingerprint_of("bonsai-4b-q1_0", "r4-web", 2560));
}

#[cfg(feature = "embeddings")]
#[test]
fn only_a_cut_input_is_reported_with_its_cut_tokens() {
    assert_eq!(cut_report(3, 0), None);
    assert_eq!(cut_report(3, 977).unwrap(), "embedding input 3 was cut: cut_tokens 977");
}

#[cfg(feature = "embeddings")]
const QWEN: [(&str, &str); 2] = [("general.basename", "qwen3-embedding"), ("general.size_label", "0.6B")];

#[cfg(feature = "embeddings")]
const BONSAI: [(&str, &str); 1] = [("general.name", "Bonsai-4B")];

/// A GGUF to read the header of: `keys`, a width, an end token and one Q8_0 matrix.
#[cfg(feature = "embeddings")]
fn header_only(dir: &std::path::Path, keys: &[(&str, &str)], width: u32, end_token: u32, model_id: &str) -> Arc<LazyEmbedder> {
    header_of_type(dir, keys, width, end_token, model_id, bfi_gguf::TYPE_Q8_0)
}

/// [`header_only`] with its matrix of GGML type `type_id`.
#[cfg(feature = "embeddings")]
fn header_of_type(dir: &std::path::Path, keys: &[(&str, &str)], width: u32, end_token: u32, model_id: &str, type_id: u32) -> Arc<LazyEmbedder> {
    use bfi_gguf::MetaValue;
    let mut meta: std::collections::BTreeMap<String, MetaValue> =
        keys.iter().map(|(k, v)| (k.to_string(), MetaValue::String(v.to_string()))).collect();
    meta.insert("general.architecture".into(), MetaValue::String("qwen3".into()));
    meta.insert("qwen3.embedding_length".into(), MetaValue::U32(width));
    meta.insert("tokenizer.ggml.eos_token_id".into(), MetaValue::U32(end_token));
    // Holds the end tokens these tests name, 151643 and 151645.
    meta.insert("tokenizer.ggml.tokens".into(), MetaValue::Array(vec![MetaValue::String("x".into()); 151_646]));
    // A `:` cannot be part of a file's name on Windows.
    let gguf = dir.join(format!("{}.gguf", model_id.replace(':', "_")));
    let ty = bfi_gguf::lookup_type(type_id).unwrap();
    // The reader removes trailing dimensions of one. Keep two rows so it sees a matrix.
    let dims = vec![32, 2];
    let data = vec![0; ty.bytes_for_elems(dims.iter().product()).unwrap() as usize];
    let matrix = bfi_gguf::writer::TensorWrite { name: "token_embd.weight".into(), dims, ty, data };
    std::fs::write(&gguf, bfi_gguf::writer::write_gguf(&meta, &[matrix]).unwrap()).unwrap();
    LazyEmbedder::new(Some(EmbedModel { gguf, model_id: model_id.into() }))
}

/// `e` neither reads nor writes vectors, and its notice says `why`.
#[cfg(feature = "embeddings")]
fn assert_refused(e: &LazyEmbedder, why: &[&str]) {
    assert_eq!(e.fingerprint(), "", "no vectors are read or written");
    let notice = e.notice().unwrap();
    assert!(why.iter().all(|part| notice.contains(part)), "{notice}");
}

#[cfg(feature = "embeddings")]
#[test]
fn regression_a_model_brings_its_own_revision_and_weights() {
    // regression: one revision and equal weights stood for every model, so a recipe of one
    // model's own would have made the others' indexes stale and changed their ranking.
    let dir = tempfile::tempdir().unwrap();
    let qwen = header_only(dir.path(), &QWEN, 1024, 151_643, "qwen3-embedding-0.6b-q8_0");
    assert_eq!(qwen.fingerprint(), "emb1|bfi|qwen3-embedding-0.6b-q8_0|r3|1024|last-token|l2");
    assert_eq!(qwen.fusion(), Fusion { k: 10.0, vector_weight: 3.0, min_share: 0.75 });

    let bonsai = header_only(dir.path(), &BONSAI, 2560, 151_645, "bonsai-4b-q1_0");
    assert_eq!(bonsai.fingerprint(), "emb1|bfi|bonsai-4b-q1_0|r4|2560|last-token|l2");
    assert_eq!(bonsai.fusion(), Fusion::EQUAL);
}

#[cfg(feature = "embeddings")]
#[test]
fn regression_a_file_with_another_end_token_leaves_the_search_to_keywords_and_says_why() {
    // regression: its vectors were stored as the model's own.
    let dir = tempfile::tempdir().unwrap();
    let wrong = header_only(dir.path(), &QWEN, 1024, 151_645, "qwen3-embedding-0.6b-q8_0");
    assert_refused(&wrong, &["embedding_refused: ", "151645"]);
}

#[cfg(feature = "embeddings")]
#[test]
fn regression_a_file_with_another_matrix_type_leaves_the_search_to_keywords_and_says_why() {
    // regression: an F16 conversion's vectors were stored as the Q8_0 file's.
    let dir = tempfile::tempdir().unwrap();
    let wrong = header_of_type(dir.path(), &QWEN, 1024, 151_643, "qwen3-embedding-0.6b-f16", bfi_gguf::TYPE_F16);
    let f16 = bfi_gguf::lookup_type(bfi_gguf::TYPE_F16).unwrap().name;
    assert_refused(&wrong, &["embedding_refused: ", f16]);
}

#[cfg(feature = "embeddings")]
#[test]
fn regression_an_id_that_contradicts_the_files_recipe_is_refused() {
    // regression: the Qwen3 file's vectors were stored under the other model's name.
    let dir = tempfile::tempdir().unwrap();
    let wrong = header_only(dir.path(), &QWEN, 1024, 151_643, "bonsai-4b-q1_0");
    assert_refused(&wrong, &[EMBED_MODEL_ENV, "bonsai-4b-q1_0", "contradicts", "qwen3-embedding-0.6b"]);
}

#[cfg(feature = "embeddings")]
#[test]
fn regression_a_width_other_than_the_recipes_is_refused() {
    // regression: a fingerprint of the Qwen3 recipe was made at any width.
    let dir = tempfile::tempdir().unwrap();
    let wrong = header_only(dir.path(), &QWEN, 2560, 151_643, "qwen3-embedding-0.6b-q8_0");
    assert_refused(&wrong, &["embedding_refused: ", "1024", "2560"]);
}

#[cfg(feature = "embeddings")]
#[test]
fn regression_an_unrecognized_id_is_told_to_match_the_files_model() {
    // regression: the notice did not say what id would be taken.
    let dir = tempfile::tempdir().unwrap();
    let wrong = header_only(dir.path(), &QWEN, 1024, 151_643, "my-embedder");
    assert_refused(&wrong, &[EMBED_MODEL_ENV, "my-embedder", "matching model id", "qwen3-embedding-0.6b"]);
}

#[cfg(feature = "embeddings")]
#[test]
fn regression_a_qwen_id_that_names_other_weights_is_refused() {
    // regression: the Q8_0 file's vectors were stored under another quantisation's name.
    let dir = tempfile::tempdir().unwrap();
    for (id, named) in [("qwen3-embedding-0.6b-q4_k_m", "q4_k_m"), ("Qwen3-Embedding-0.6B-F16", "F16")] {
        let wrong = header_only(dir.path(), &QWEN, 1024, 151_643, id);
        assert_refused(&wrong, &[EMBED_MODEL_ENV, named, "matching model id"]);
    }
}

#[cfg(feature = "embeddings")]
#[test]
fn regression_an_id_claiming_the_qwen_recipe_for_another_model_is_refused() {
    // regression: Bonsai's vectors were stored under the Qwen3 model's name.
    let dir = tempfile::tempdir().unwrap();
    let wrong = header_only(dir.path(), &BONSAI, 2560, 151_645, "qwen3-embedding-0.6b-q8_0");
    assert_refused(&wrong, &[EMBED_MODEL_ENV, "claims qwen3-embedding-0.6b"]);
}

#[cfg(feature = "embeddings")]
#[test]
fn regression_a_qwen_id_with_a_colon_or_a_dot_labels_qwen_and_never_bonsai() {
    // regression: such an id claimed no recipe, so Bonsai's vectors were stored under it.
    let dir = tempfile::tempdir().unwrap();
    for id in ["qwen3-embedding-0.6b:q8_0", "qwen3-embedding-0.6b.gguf"] {
        let qwen = header_only(dir.path(), &QWEN, 1024, 151_643, id);
        assert_eq!(qwen.fingerprint(), format!("emb1|bfi|{id}|r3|1024|last-token|l2"));

        let bonsai = header_only(dir.path(), &BONSAI, 2560, 151_645, id);
        assert_refused(&bonsai, &[EMBED_MODEL_ENV, id, "claims qwen3-embedding-0.6b"]);
    }
}

#[cfg(feature = "embeddings")]
#[test]
fn an_alias_that_claims_no_other_recipe_is_accepted_as_it_is_written() {
    let dir = tempfile::tempdir().unwrap();
    let qwen = header_only(dir.path(), &QWEN, 1024, 151_643, "Qwen3-Embedding-0.6B");
    assert_eq!(qwen.fingerprint(), "emb1|bfi|Qwen3-Embedding-0.6B|r3|1024|last-token|l2");
    assert_eq!(qwen.notice(), None);

    let bonsai = header_only(dir.path(), &BONSAI, 2560, 151_645, "my-embedder");
    assert_eq!(bonsai.fingerprint(), "emb1|bfi|my-embedder|r4|2560|last-token|l2");
    assert_eq!(bonsai.notice(), None);
}
