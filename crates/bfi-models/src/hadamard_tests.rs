//! Tests of [`super`]: the transform's order, and every contract a header may break. A
//! folded model against its plain twin is in `lib_hybrid_tests.rs`.

use super::*;
use bfi_core::CpuBackend;
use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{lookup_type, TYPE_F32};

type Meta = BTreeMap<String, MetaValue>;

fn text(s: &str) -> MetaValue {
    MetaValue::String(s.into())
}

fn ints(values: &[i32]) -> MetaValue {
    MetaValue::Array(values.iter().map(|&v| MetaValue::I32(v)).collect())
}

fn names(names: &[&str]) -> MetaValue {
    MetaValue::Array(names.iter().map(|n| text(n)).collect())
}

const SIGNS: [i32; 8] = [1, -1, 1, 1, -1, 1, -1, 1];

/// A version-1 contract over rows of 8 in blocks of 4, with `edits` (`None` removes a key).
fn contract(edits: &[(&str, Option<MetaValue>)]) -> Meta {
    let keys = [
        ("version", MetaValue::U32(1)),
        ("block_size", MetaValue::U32(4)),
        ("transform", text("normalized-sylvester-walsh-hadamard")),
        ("axis", text("input-last-dimension")),
        ("sign_mode", text("explicit")),
        ("sign_widths", ints(&[8])),
        ("sign_values", ints(&SIGNS)),
        ("weight_names", names(&["output.weight", "blk.0.ssm_out.weight"])),
        ("inverse_weight_names", names(&["token_embd.weight"])),
        ("gdn_v_grouped", MetaValue::Bool(true)),
    ];
    let mut meta: Meta = keys.into_iter().map(|(k, v)| (format!("{PREFIX}{k}"), v)).collect();
    for (key, value) in edits {
        let key = format!("{PREFIX}{key}");
        match value {
            Some(v) => meta.insert(key, v.clone()),
            None => meta.remove(&key),
        };
    }
    meta
}

/// The folding of `meta` over a file of 8-wide matrices `tensors`.
fn parse(meta: &Meta, tensors: &[&str]) -> anyhow::Result<Option<Folding>> {
    let ty = lookup_type(TYPE_F32).unwrap();
    let matrix = |name: &&str| TensorWrite { name: name.to_string(), dims: vec![8, 2], ty, data: vec![0; 64] };
    let bytes = write_gguf(meta, &tensors.iter().map(matrix).collect::<Vec<_>>()).unwrap();
    Folding::parse(&ModelHeader::from_bytes(&bytes).unwrap(), Some(VHeads { k_heads: 2, v_heads: 4, head_dim: 2 }))
}

const UNTIED: &[&str] = &["token_embd.weight", "output.weight", "blk.0.ssm_out.weight", "blk.0.ssm_beta.weight"];
const TIED: &[&str] = &["token_embd.weight", "blk.0.ssm_out.weight"];

fn row(values: [f32; 8]) -> Tensor {
    tutil::f32_tensor(vec![1, 8], values.to_vec())
}

fn values(x: &Tensor) -> &[f32] {
    tutil::as_f32(x).unwrap()
}

#[test]
fn an_input_is_signed_then_transformed_and_a_table_row_the_other_way_round() {
    let folding = parse(&contract(&[]), UNTIED).unwrap().unwrap();
    let head = folding.head(false, 8).unwrap().unwrap();
    // Signed: [1, -2, 3, 4 | -5, 6, -7, 8]. H of 4 over 2: sums under ++++, +-+-, ++--, +--+.
    let x = row([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let y = head.apply(&CpuBackend, &x).unwrap();
    assert_eq!(values(&y), &[3.0, 1.0, -4.0, 2.0, 1.0, -13.0, 0.0, 2.0]);
    let mut back = y;
    folding.embedding(8).unwrap().unwrap().undo(&CpuBackend, &mut back).unwrap();
    assert_eq!(values(&back), values(&x));
}

#[test]
fn only_the_listed_weights_are_folded_and_ssm_out_reads_its_heads_grouped() {
    let folding = parse(&contract(&[("sign_mode", Some(text("identity")))]), UNTIED).unwrap().unwrap();
    assert!(folding.of("blk.0.ssm_beta.weight", 8).unwrap().is_none());
    // V heads 0..4 of two values, tiled over two K heads: 0 and 2 read K head 0.
    let x = row([0.0, 1.0, 10.0, 11.0, 20.0, 21.0, 30.0, 31.0]);
    let ssm_out = folding.of("blk.0.ssm_out.weight", 8).unwrap().unwrap();
    let grouped = row([0.0, 1.0, 20.0, 21.0, 10.0, 11.0, 30.0, 31.0]);
    let plain = folding.head(false, 8).unwrap().unwrap();
    let (got, want) = (ssm_out.apply(&CpuBackend, &x).unwrap(), plain.apply(&CpuBackend, &grouped).unwrap());
    assert_eq!(values(&got), values(&want));
    let tiled = parse(&contract(&[("sign_mode", Some(text("identity"))), ("gdn_v_grouped", None)]), UNTIED).unwrap().unwrap();
    let got = tiled.of("blk.0.ssm_out.weight", 8).unwrap().unwrap().apply(&CpuBackend, &x).unwrap();
    assert_eq!(values(&got), values(&plain.apply(&CpuBackend, &x).unwrap()));
}

#[test]
fn rows_the_caller_is_done_with_are_folded_in_place_with_the_same_bits() {
    let folding = parse(&contract(&[]), UNTIED).unwrap().unwrap();
    for (name, in_place) in [("output.weight", true), ("blk.0.ssm_out.weight", false)] {
        let fold = folding.of(name, 8).unwrap();
        let x = row([0.1, -2.3, 3.7, 4.9, 5.3, 6.1, -7.7, 8.9]);
        let want = folded(&fold, &CpuBackend, &x).unwrap().into_owned();
        let at = values(&x).as_ptr();
        let got = fold_owned(&fold, &CpuBackend, x).unwrap();
        let bits = |t: &Tensor| values(t).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want), "{name}");
        assert_eq!(values(&got).as_ptr() == at, in_place, "{name}: regrouping needs a copy, nothing else does");
    }
}

#[test]
fn a_tied_file_folds_the_embedding_as_the_head_too() {
    let v2 = [
        ("version", Some(MetaValue::U32(2))),
        ("tied_output", Some(MetaValue::Bool(true))),
        ("weight_names", Some(names(&["blk.0.ssm_out.weight"]))),
    ];
    let folding = parse(&contract(&v2), TIED).unwrap().unwrap();
    assert!(folding.head(true, 8).unwrap().is_some() && folding.embedding(8).unwrap().is_some());
    assert!(parse(&contract(&v2), UNTIED).is_err(), "tied, with an output.weight");
    assert!(parse(&contract(&[v2[0].clone(), v2[2].clone()]), TIED).is_err(), "version 2 without tied_output");
    assert!(parse(&contract(&[v2[1].clone(), v2[2].clone()]), TIED).is_err(), "tied_output in version 1");
    assert!(parse(&contract(&[v2[2].clone()]), TIED).is_err(), "a folded embedding as an untied output");
    let mut plain_table = contract(&v2);
    plain_table.remove("prism.hadamard.inverse_weight_names");
    assert!(parse(&plain_table, TIED).is_err(), "tied to a plain embedding");
}

#[test]
fn regression_a_contract_bfi_does_not_run_whole_is_refused() {
    // regression: the keys were not read, so such a file loaded and answered nonsense.
    assert!(parse(&Meta::new(), UNTIED).unwrap().is_none(), "a plain file");
    parse(&contract(&[]), UNTIED).unwrap().unwrap();
    let refused = [
        ("version", None),
        ("version", Some(MetaValue::U32(3))),
        ("block_size", None),
        ("block_size", Some(MetaValue::U32(0))),
        ("block_size", Some(MetaValue::U32(6))),
        ("block_size", Some(MetaValue::U32(16))),
        ("transform", Some(text("dct"))),
        ("axis", Some(text("output"))),
        ("sign_mode", Some(text("random"))),
        ("sign_widths", None),
        ("sign_widths", Some(ints(&[]))),
        ("sign_widths", Some(ints(&[-8]))),
        ("sign_widths", Some(ints(&[4]))),
        ("sign_widths", Some(ints(&[4, 4]))),
        ("sign_widths", Some(ints(&[16]))),
        ("sign_values", Some(ints(&[1; 12]))),
        ("sign_values", Some(ints(&[1, 1, 1, 0, 1, 1, 1, 1]))),
        ("weight_names", None),
        ("weight_names", Some(names(&["output.weight", "output.weight"]))),
        ("weight_names", Some(names(&["blk.0.ssm_beta.weight"]))),
        ("weight_names", Some(names(&["blk.x.ssm_out.weight"]))),
        ("weight_names", Some(names(&["blk.7.ssm_out.weight"]))),
        ("inverse_weight_names", Some(names(&["output.weight"]))),
        // Read as false, a flag of another type would load a grouped file ungrouped.
        ("gdn_v_grouped", Some(text("true"))),
        ("gdn_v_grouped", Some(MetaValue::I32(-1))),
        ("gdn_v_grouped", Some(MetaValue::U32(1))),
        ("tied_output", Some(text("true"))),
        ("rotation", Some(text("a key from a later version"))),
    ];
    for (key, value) in refused {
        let got = parse(&contract(&[(key, value.clone())]), UNTIED);
        assert!(got.is_err(), "{key} = {value:?}");
    }
}

#[test]
fn regression_an_architecture_without_the_transform_refuses_a_folded_file() {
    // regression: every architecture loaded such a file as if its weights were plain.
    for arch in ["qwen3", "llama", "gemma3", "phi3"] {
        for (key, value) in [("version", MetaValue::U32(1)), ("tied_output", MetaValue::Bool(true))] {
            let meta = Meta::from([("general.architecture".to_string(), text(arch)), (format!("{PREFIX}{key}"), value)]);
            let bytes = write_gguf(&meta, &[]).unwrap();
            let file = bfi_gguf::GgufFile::from_bytes("folded.gguf", bytes).unwrap();
            let err = crate::load_model(&file, Arc::new(CpuBackend)).err().expect("refused");
            assert!(format!("{err:#}").contains("Hadamard-folded weights"), "{arch}: {err:#}");
            if arch == "qwen3" {
                let err = crate::qwen3::streamed_base(file.header(), "browser engine", None).err().expect("refused");
                assert!(err.to_string().contains("Hadamard-folded weights"), "{err}");
            }
        }
    }
}
