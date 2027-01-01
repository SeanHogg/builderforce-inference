//! `fit`: what a host is told of a file before a load is the load's own plan.

use std::collections::VecDeque;
use std::path::PathBuf;

use bfi_gguf::writer::write_gguf;
use bfi_gguf::ModelHeader;
use bfi_models::kv_plan::kv_bytes_per_token_as;
use bfi_models::lora::write_f32_tensors;
use bfi_models::{sequence_shape, ExpertSizes, LoraAdapter};

use super::*;
use crate::errors::Kind;
use crate::test_support::block_on;
use crate::test_support::header_fixture::{self, moe_gguf};
use crate::{ByteSource, Device, Loaded};

#[path = "../tests/toy/mod.rs"]
mod toy;

#[path = "../../bfi-models/src/mamba/fixture.rs"]
mod mamba_fixture;

/// The host of `loaded`, which has the same K/V budget.
const HOST: HostProfile = HostProfile { cpu_kv_budget_bytes: 1 << 20, cpu_memory_cap: u64::MAX };

/// `bytes` as a file on disk.
struct OnDisk {
    _dir: tempfile::TempDir,
    path: PathBuf,
}

impl OnDisk {
    fn new(bytes: &[u8]) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        std::fs::write(&path, bytes).unwrap();
        Self { _dir: dir, path }
    }

    fn path(&self) -> &str {
        self.path.to_str().unwrap()
    }
}

/// Whole streams, one after another, each ending once.
struct Streams(VecDeque<Vec<u8>>);

impl Streams {
    fn of(files: &[&[u8]]) -> Self {
        Self(files.iter().map(|f| f.to_vec()).collect())
    }
}

impl ByteSource for Streams {
    async fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        if self.0.is_empty() {
            return Ok(None);
        }
        Ok(Some(self.0.pop_front().unwrap()))
    }
}

/// Load what `source` streams onto the CPU of a host that lets a model take `cap` bytes.
fn load_from(source: &mut impl ByteSource, cap: u64, options: &Value) -> Result<Loaded, EngineError> {
    let profile = HostProfile { cpu_kv_budget_bytes: 1 << 20, cpu_memory_cap: cap };
    block_on(crate::loader::load(&Device::Cpu, &profile, source, 0.0, &mut |_, _| (), LoadOptions::from_json(Some(options))))
}

fn loaded(bytes: &[u8], cap: u64, options: &Value) -> Result<Loaded, EngineError> {
    load_from(&mut Streams::of(&[bytes]), cap, options)
}

fn report_cap(file: &OnDisk, cap: u64, options: &Value) -> Result<Value, EngineError> {
    let profile = HostProfile { cpu_kv_budget_bytes: 1 << 20, cpu_memory_cap: cap };
    fit(file.path(), &LoadOptions::from_json(Some(options)), &profile)
}

fn report(file: &OnDisk, options: &Value) -> Result<Value, EngineError> {
    report_cap(file, u64::MAX, options)
}

#[test]
fn a_dense_models_report_is_the_loads_own_plan() {
    let bytes = toy::gguf();
    let file = OnDisk::new(&bytes);
    let admitted = loaded(&bytes, u64::MAX, &json!({})).unwrap();
    let told = report(&file, &json!({})).unwrap();
    assert_eq!(
        told["needBytes"].as_u64().unwrap(),
        admitted.takes,
        "the figure is the load's admission, not an estimate of it"
    );
    assert_eq!(told["contextTokens"].as_u64().unwrap(), admitted.info().context_tokens as u64);
    assert_eq!((told["device"].as_str(), told["kvDtype"].as_str()), (Some("cpu"), Some("f32")));
    assert_eq!(told["unknowns"], json!([]));
    assert!(told.get("experts").is_none() && told.get("detail").is_none());
    let breakdown = &told["breakdown"];
    let parts = ["weightsBytes", "kvCacheBytes", "recurrentStateBytes", "workingSetBytes", "stepBytes"]
        .map(|key| breakdown[key].as_u64().unwrap());
    assert_eq!(parts.iter().sum::<u64>(), admitted.takes, "the parts are the whole");
    assert_eq!(parts[2], 0, "a dense model keeps no recurrent state");
    assert!(told["fits"].as_bool().unwrap());

    // At the admission boundary the answer turns, exactly where the load is refused.
    assert!(report_cap(&file, admitted.takes, &json!({})).unwrap()["fits"].as_bool().unwrap());
    let over = report_cap(&file, admitted.takes - 1, &json!({})).unwrap();
    assert!(!over["fits"].as_bool().unwrap());
    assert!(over["detail"].as_str().unwrap().contains("over this host's"), "{over}");
    assert!(loaded(&bytes, admitted.takes - 1, &json!({})).is_err(), "the load agrees");
}

#[test]
fn a_draft_is_counted_as_the_load_expects_it() {
    let bytes = toy::gguf();
    let file = OnDisk::new(&bytes);
    let plain = report(&file, &json!({})).unwrap();
    let told = report(&file, &json!({ "draftModel": { "totalBytes": 1000 } })).unwrap();
    // A draft is expected to take its file and what the target takes beside its weights.
    let beside_weights = plain["needBytes"].as_u64().unwrap() - plain["breakdown"]["weightsBytes"].as_u64().unwrap();
    let draft = 1000 + beside_weights;
    assert_eq!(told["breakdown"]["draftBytes"].as_u64().unwrap(), draft);
    assert_eq!(told["needBytes"].as_u64().unwrap(), plain["needBytes"].as_u64().unwrap() + draft);
    assert!(plain["breakdown"].get("draftBytes").is_none());
}

#[test]
fn an_adapter_is_the_base_weights_and_the_f32_merge_growth() {
    let bytes = toy::gguf_of("qwen3", bfi_gguf::TYPE_Q4_K);
    let file = OnDisk::new(&bytes);
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("adapter_config.json"), json!({ "r": 1 }).to_string()).unwrap();
    // The toy packs a matrix only when its rows are whole Q4_K blocks: the 256-wide down
    // projections are packed, the 128-wide q/k/v stay F32 — and a target held F32 merged as
    // f32 grows nothing. The packed target is `mlp.down_proj` (`blk.0.ffn_down.weight`).
    let safetensors = write_f32_tensors(&[
        ("model.layers.0.mlp.down_proj.lora_A.weight", vec![1, 256], vec![0.1; 256]),
        ("model.layers.0.mlp.down_proj.lora_B.weight", vec![128, 1], vec![0.1; 128]),
    ]);
    std::fs::write(dir.path().join("adapter_model.safetensors"), &safetensors).unwrap();

    let told = report(&file, &json!({ "loraAdapter": { "dir": dir.path().to_str().unwrap() } })).unwrap();
    let header = ModelHeader::from_bytes(&bytes).unwrap();
    let adapter = LoraAdapter::from_dir(dir.path()).unwrap();
    let growth = adapter.extra_bytes(&header);
    assert!(growth > 0, "a packed target merged as f32 grows");
    // The adapter itself — A[1,256] and B[128,1] as f32 — is held while it merges.
    let held = adapter.held_bytes();
    assert_eq!(held, (256 + 128) * 4);
    assert_eq!(told["breakdown"]["loraMergeBytes"].as_u64().unwrap(), growth, "the load's own merge figure");
    assert_eq!(told["breakdown"]["loraAdapterBytes"].as_u64().unwrap(), safetensors.len() as u64);
    assert_eq!(told["unknowns"], json!([]), "the adapter was read: nothing is unknown");

    // The merge peak over the base alone is the f32 growth PLUS the held adapter.
    let plain = report(&file, &json!({})).unwrap();
    assert_eq!(
        told["needBytes"].as_u64().unwrap() - plain["needBytes"].as_u64().unwrap(),
        growth + held,
        "the adapter's own weights are counted in the merge peak, not only the growth"
    );

    // The whole is what a load with the adapter admits.
    let options = json!({ "loraAdapter": { "totalBytes": safetensors.len(), "config": { "r": 1 } } });
    let mut source = Streams::of(&[&safetensors, &bytes]);
    let takes = load_from(&mut source, u64::MAX, &options).unwrap().takes;
    assert_eq!(told["needBytes"].as_u64().unwrap(), takes);

    // Admission counts the held adapter too: the boundary turns exactly at `takes`.
    let mut enough = Streams::of(&[&safetensors, &bytes]);
    assert!(load_from(&mut enough, takes, &options).is_ok());
    let mut short = Streams::of(&[&safetensors, &bytes]);
    assert!(load_from(&mut short, takes - 1, &options).is_err(), "a byte short of the merge peak is refused");

    // A stream-declared adapter counts its file bytes and names the growth it could not read.
    let declared = report(&file, &json!({ "loraAdapter": { "totalBytes": safetensors.len(), "config": { "r": 1 } } })).unwrap();
    assert_eq!(declared["breakdown"]["loraMergeBytes"], json!(0));
    assert_eq!(declared["breakdown"]["loraAdapterBytes"].as_u64().unwrap(), safetensors.len() as u64);
    assert_eq!(declared["unknowns"].as_array().unwrap().len(), 1);
    assert!(declared["unknowns"][0].as_str().unwrap().contains("loraMergeBytes"), "{declared}");
}

#[test]
fn a_recurrent_models_report_is_state_not_kv() {
    let bytes = header_fixture::gguf("qwen35", &header_fixture::sizes([4, 16, 4, 2, 8]), None);
    let file = OnDisk::new(&bytes);
    let told = report(&file, &json!({})).unwrap();
    let header = ModelHeader::from_bytes(&bytes).unwrap();
    let opts = LoadOptions::from_json(Some(&json!({})));
    let shape = sequence_shape(&header).unwrap();
    let planned = shape.cpu_served_context(HOST.cpu_kv_budget_bytes, opts.cpu_kv_dtype());
    assert_eq!(told["breakdown"]["recurrentStateBytes"].as_u64().unwrap(), shape.recurrent_bytes);
    assert!(shape.recurrent_bytes > 0, "a hybrid keeps state beside its K/V");
    assert_eq!(
        told["breakdown"]["kvCacheBytes"].as_u64().unwrap(),
        kv_bytes_per_token_as(&shape.kv, opts.cpu_kv_dtype()) * planned as u64
    );
    assert_eq!(told["contextTokens"].as_u64().unwrap(), planned as u64);
    assert!(told["fits"].as_bool().unwrap());
}

#[test]
fn a_fully_recurrent_model_that_cannot_serve_fits_nothing() {
    let (meta, tensors) = mamba_fixture::parts(false);
    let bytes = write_gguf(&meta, &tensors).unwrap();
    let file = OnDisk::new(&bytes);
    // The state cannot shrink with the context: under a budget below it, nothing is served.
    let refused = report(&file, &json!({ "kvBudgetBytes": 127 })).unwrap();
    assert!(!refused["fits"].as_bool().unwrap());
    assert_eq!(refused["contextTokens"], json!(0));
    assert!(refused["detail"].as_str().unwrap().contains("bytes of recurrent state exceed kvBudgetBytes (127)"), "{refused}");
    let fits = report(&file, &json!({})).unwrap();
    assert!(fits["fits"].as_bool().unwrap());
    assert_eq!(fits["breakdown"]["recurrentStateBytes"].as_u64().unwrap(), 128);
    assert_eq!(fits["breakdown"]["kvCacheBytes"], json!(0), "no attention layer, no K/V cache");
}

#[test]
fn a_model_with_experts_reports_where_they_go() {
    let bytes = moe_gguf();
    let file = OnDisk::new(&bytes);
    let header = ModelHeader::from_bytes(&bytes).unwrap();
    let sizes = ExpertSizes::of(&header).unwrap().unwrap();
    let takes = loaded(&bytes, u64::MAX, &json!({})).unwrap().takes;

    // Room for all of it: resident, and the whole is the load's admission.
    let resident = report_cap(&file, takes, &json!({})).unwrap();
    assert_eq!(resident["experts"]["placement"], json!("memory"));
    assert_eq!(resident["needBytes"].as_u64().unwrap(), takes);
    assert!(resident["fits"].as_bool().unwrap());
    assert_eq!(resident["experts"]["totalBytes"].as_u64().unwrap(), sizes.total_bytes);

    // One byte short: the experts are read from disk, through what the room leaves them. The
    // report plans against the host's budget as a fixed machine (no snapshot of the moment's
    // free memory), so a paged model's stated need never exceeds the budget it planned against.
    let paged = report_cap(&file, takes - 1, &json!({})).unwrap();
    assert_eq!(paged["experts"]["placement"], json!("disk"));
    let budget = paged["experts"]["budgetBytes"].as_u64().unwrap();
    assert!((sizes.min_budget..sizes.memory_bytes).contains(&budget), "{budget}");
    let need = sizes.others(takes) + budget;
    assert_eq!(paged["needBytes"].as_u64().unwrap(), need);
    assert!(paged["fits"].as_bool().unwrap(), "a model the load admits by paging is not reported unfit");
    assert!(need <= paged["budgetBytes"].as_u64().unwrap(), "{paged}");

    // Below the least the experts run in: refused in the load's words.
    let refused = report_cap(&file, sizes.least(takes) - 1, &json!({})).unwrap();
    assert_eq!(refused["experts"]["placement"], json!("refused"));
    assert!(!refused["fits"].as_bool().unwrap());
    assert!(refused["detail"].as_str().unwrap().starts_with("cpu_memory_exceeded: "), "{refused}");

    // `all` is never read from disk, so a model that does not fit whole is refused.
    let all = report_cap(&file, takes - 1, &json!({ "expertMemory": "all" })).unwrap();
    assert_eq!(all["experts"]["placement"], json!("refused"));
    assert!(!all["fits"].as_bool().unwrap());
}

#[test]
fn a_header_the_load_refuses_gets_no_report() {
    let bytes = header_fixture::gguf("mixtral", &header_fixture::sizes([1, 32, 2, 1, 16]), None);
    let file = OnDisk::new(&bytes);
    let e = report(&file, &json!({})).unwrap_err();
    assert_eq!(e.kind, Kind::LoadFailed, "{e}");
    assert!(e.to_string().contains("mixtral"), "{e}");
}

#[test]
fn a_file_that_cannot_be_read_and_options_the_load_refuses_are_errors() {
    let e = fit("no such file.gguf", &LoadOptions::default(), &HOST).unwrap_err().to_string();
    assert!(e.starts_with("load_failed: ") && e.contains("(modelPath no such file.gguf)"), "{e}");
    let file = OnDisk::new(&toy::gguf());
    let e = report(&file, &json!({ "expertMemory": "lots" })).unwrap_err().to_string();
    assert!(e.starts_with("load_failed: ") && e.contains("expertMemory"), "{e}");
}
