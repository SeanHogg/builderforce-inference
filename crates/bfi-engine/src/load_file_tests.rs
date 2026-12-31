//! `modelPath` and `expertMemory`: a model read from its file, and where its experts go.

use std::cell::Cell;
use std::collections::VecDeque;
use std::path::PathBuf;

use bfi_gguf::writer::{write_split_gguf, TensorWrite};
use bfi_gguf::{lookup_type, GgufFile, PartName};
use bfi_models::lora::write_f32_tensors;
use bfi_models::ExpertSizes;

use super::*;
use crate::errors::error;
use crate::experts::process::{on, INEXACT};
use crate::test_support::{block_on, header_fixture::moe_gguf};

#[path = "load_room_tests.rs"]
mod room;

#[path = "load_family_tests.rs"]
mod family;

#[path = "paged_prompt_tests.rs"]
mod paged_prompt;

#[path = "resident_prompt_tests.rs"]
mod resident_prompt;

#[path = "expert_sizes_tests.rs"]
mod sizes_before_a_load;

#[path = "../tests/toy/mod.rs"]
mod toy;

const GIB: u64 = 1 << 30;

/// Streams one after another in 256-byte chunks, each ending once.
struct Streams {
    left: VecDeque<VecDeque<Vec<u8>>>,
    read: usize,
    /// How often the rest of a stream was given up.
    skipped: usize,
    /// How many more tensors a host waits for.
    patience: Cell<usize>,
}

impl Streams {
    fn of(files: &[&[u8]]) -> Self {
        let left = files.iter().map(|f| f.chunks(256).map(<[u8]>::to_vec).collect()).collect();
        Self { left, read: 0, skipped: 0, patience: Cell::new(usize::MAX) }
    }
}

impl ByteSource for Streams {
    async fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        let chunk = self.left.front_mut().and_then(VecDeque::pop_front);
        if chunk.is_none() {
            self.left.pop_front();
        }
        self.read += chunk.as_ref().map_or(0, Vec::len);
        Ok(chunk)
    }

    async fn skip_rest(&mut self) -> Result<(), EngineError> {
        self.left.pop_front();
        self.skipped += 1;
        Ok(())
    }

    fn still_wanted(&self) -> Result<(), EngineError> {
        let left = self.patience.get().checked_sub(1);
        self.patience.set(left.ok_or_else(|| error(Kind::LoadFailed, "given up"))?);
        Ok(())
    }
}

/// `bytes` as a file, and what the host says of it.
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

    /// `options` with this file's `modelPath`.
    fn and(&self, mut options: Value) -> Value {
        options["modelPath"] = self.path.to_str().unwrap().into();
        options
    }
}

/// Load what `source` streams onto the CPU of a host that lets a model take `cap` bytes.
fn load_from(source: &mut impl ByteSource, cap: u64, options: &Value) -> Result<Loaded, EngineError> {
    let profile = HostProfile { cpu_kv_budget_bytes: 1 << 20, cpu_memory_cap: cap };
    block_on(load(&Device::Cpu, &profile, source, 0.0, &mut |_, _| (), LoadOptions::from_json(Some(options))))
}

fn loaded(bytes: &[u8], cap: u64, options: &Value) -> Result<Loaded, EngineError> {
    load_from(&mut Streams::of(&[bytes]), cap, options)
}

fn refusal(result: Result<Loaded, EngineError>) -> EngineError {
    result.err().expect("the load is refused")
}

fn logits(loaded: &mut Loaded) -> Vec<f32> {
    forward(loaded, &[0, 1, 2])
}

fn forward(loaded: &mut Loaded, tokens: &[u32]) -> Vec<f32> {
    match &mut loaded.model {
        Runner::Cpu(session, _) => session.forward(tokens).unwrap(),
        #[cfg(feature = "webgpu")]
        Runner::Gpu(_) => panic!("a load onto the CPU"),
    }
}

/// The toy with experts, their sizes, and what the model takes with all of them in memory.
fn moe() -> (Vec<u8>, ExpertSizes, u64) {
    let bytes = moe_gguf();
    let sizes = ExpertSizes::of(&ModelHeader::from_bytes(&bytes).unwrap()).unwrap().unwrap();
    let takes = loaded(&bytes, u64::MAX, &json!({})).unwrap().takes;
    (bytes, sizes, takes)
}

fn budget(loaded: &Loaded) -> u64 {
    loaded.paged().expect("its experts are read from disk").now().budget_bytes
}

#[test]
fn a_file_gives_the_model_of_its_stream_and_ends_the_stream_early() {
    let bytes = toy::gguf();
    let file = OnDisk::new(&bytes);
    let mut source = Streams::of(&[&bytes]);
    let mut read = load_from(&mut source, u64::MAX, &file.and(json!({}))).unwrap();
    let mut streamed = loaded(&bytes, u64::MAX, &json!({})).unwrap();
    assert_eq!(read.info(), streamed.info());
    assert_eq!(logits(&mut read), logits(&mut streamed));
    let header = ModelHeader::from_bytes(&bytes).unwrap().tensor_data_offset as usize;
    assert_eq!(source.skipped, 1);
    assert!((header..header + 256).contains(&source.read), "{} bytes read of a header of {header}", source.read);
}

#[test]
fn progress_counts_the_bytes_that_are_read_from_the_file() {
    let bytes = toy::gguf();
    let file = OnDisk::new(&bytes);
    let options = LoadOptions::from_json(Some(&file.and(json!({}))));
    let mut seen = Vec::new();
    let mut source = Streams::of(&[&bytes]);
    let mut progress = |done, total| seen.push((done, total));
    block_on(load(&Device::Cpu, &HostProfile::native(GIB), &mut source, 7.0, &mut progress, options)).unwrap();
    let header = ModelHeader::from_bytes(&bytes).unwrap();
    let total: u64 = header.tensors.iter().map(|t| t.nbytes().unwrap()).sum();
    assert_eq!((seen.len(), seen.last()), (header.tensors.len(), Some(&(total as f64, total as f64))));
    assert!(seen.is_sorted());
}

#[test]
fn a_file_that_is_not_the_streams_is_refused() {
    let bytes = toy::gguf();
    let header = ModelHeader::from_bytes(&bytes).unwrap().tensor_data_offset as usize;
    let mut other = bytes.clone();
    other[header / 2] ^= 1;
    for (what, on_disk, stream) in [("another header", &other, &bytes[..]), ("a stream that ends", &bytes, &bytes[..header - 1])] {
        let file = OnDisk::new(on_disk);
        let mut source = Streams::of(&[stream]);
        let e = refusal(load_from(&mut source, u64::MAX, &file.and(json!({}))));
        assert_eq!((e.kind, source.skipped), (Kind::LoadFailed, 0), "{what}");
        // Changing the header may leave one that cannot be read.
        assert!(e.to_string().contains("modelPath") && e.to_string().contains("model.gguf"), "{what}: {e}");
    }
    let mut source = Streams::of(&[&bytes]);
    let e = refusal(load_from(&mut source, u64::MAX, &json!({ "modelPath": "no such file.gguf" })));
    assert!(e.to_string().starts_with("load_failed: ") && e.to_string().contains("(modelPath no such file.gguf)"), "{e}");
}

#[test]
fn regression_a_file_put_in_the_models_place_after_the_comparison_is_not_loaded() {
    // regression: the path was opened again after the headers were compared, so what it led to
    // by then was loaded unseen.
    struct Replacing<'a> {
        stream: Streams,
        file: &'a OnDisk,
    }
    impl ByteSource for Replacing<'_> {
        async fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
            self.stream.next_chunk().await
        }

        /// The headers have been compared.
        async fn skip_rest(&mut self) -> Result<(), EngineError> {
            std::fs::rename(&self.file.path, self.file.path.with_extension("old")).unwrap();
            std::fs::write(&self.file.path, toy::gguf()).unwrap();
            self.stream.skip_rest().await
        }
    }
    let (bytes, _, takes) = moe();
    let mut want = loaded(&bytes, takes, &json!({})).unwrap();
    let (split, first) = in_two_files(&bytes);
    for (file, stream) in [(OnDisk::new(&bytes), &bytes), (split, &first)] {
        let mut source = Replacing { stream: Streams::of(&[stream]), file: &file };
        // Paged experts are read again after the load.
        let mut read = load_from(&mut source, takes - 1, &file.and(json!({}))).unwrap();
        assert_eq!(source.stream.skipped, 1);
        assert_eq!(logits(&mut read), logits(&mut want));
        want.model.rewind(0);
    }
}

#[test]
fn a_host_that_gives_up_ends_a_load_from_a_file() {
    let bytes = toy::gguf();
    let file = OnDisk::new(&bytes);
    let mut source = Streams::of(&[&bytes]);
    source.patience = Cell::new(3);
    let e = refusal(load_from(&mut source, u64::MAX, &file.and(json!({}))));
    assert_eq!(e.to_string(), "load_failed: given up");
}

#[test]
fn experts_that_fit_are_in_memory_with_and_without_a_file() {
    let (bytes, sizes, takes) = moe();
    let resident = json!({ "memory": "resident", "fileBytes": sizes.total_bytes, "bytesPerToken": sizes.token_bytes });
    let file = OnDisk::new(&bytes);
    for options in [json!({}), json!({ "expertMemory": "all" }), file.and(json!({ "expertMemory": "auto" }))] {
        let loaded = loaded(&bytes, takes, &options).unwrap();
        assert_eq!(loaded.info().to_json()["experts"], resident, "{options}");
    }
    assert!(loaded(&toy::gguf(), u64::MAX, &json!({})).unwrap().info().to_json().get("experts").is_none(), "a model without");
}

#[test]
fn a_model_too_large_for_its_host_pages_from_its_file_only() {
    let (bytes, sizes, takes) = moe();
    let e = refusal(loaded(&bytes, takes - 1, &json!({})));
    assert_eq!(e.kind, Kind::CpuMemoryExceeded);
    assert!(e.to_string().ends_with("(with modelPath, the path of the model's file, its experts could be read from disk)"), "{e}");

    let file = OnDisk::new(&bytes);
    let mut source = Streams::of(&[&bytes]);
    let mut paged = on(INEXACT, || load_from(&mut source, takes - 1, &file.and(json!({})))).unwrap();
    assert_eq!(source.skipped, 1);
    let experts = paged.info().to_json()["experts"].clone();
    assert_eq!((&experts["memory"], &experts["fileBytes"], &experts["bytesRead"]), (&json!("paged"), &json!(sizes.total_bytes), &json!(0)));
    // The experts and the prefix cache have what the others leave.
    let budget = budget(&paged);
    assert!((sizes.min_budget..sizes.memory_bytes).contains(&budget), "{budget}");
    let cache = sizes.memory_bytes - 1 - budget;
    assert!(paged.prefix.fits(cache as usize) && !paged.prefix.fits(cache as usize + 1), "a cache of {cache} bytes");

    let mut whole = loaded(&bytes, takes, &json!({})).unwrap();
    assert_eq!(logits(&mut paged), logits(&mut whole));
    let used = paged.paged().unwrap().now();
    assert!(used.bytes_read > 0 && used.peak_bytes <= budget, "{used:?}");
}

#[test]
fn the_hosts_limit_is_a_ceiling_for_every_setting_where_the_free_memory_is_not_known_exactly() {
    let (bytes, sizes, takes) = moe();
    let file = OnDisk::new(&bytes);
    let least = sizes.least(takes);
    let size = sizes.min_budget + 100;
    let sized = sizes.others(takes) + size;
    for (setting, enough, budget_then) in [("auto".to_string(), least, sizes.min_budget), (size.to_string(), sized, size)] {
        let options = file.and(json!({ "expertMemory": setting }));
        assert_eq!(budget(&on(INEXACT, || loaded(&bytes, enough, &options)).unwrap()), budget_then, "{setting}");
        let e = refusal(loaded(&bytes, enough - 1, &options));
        assert!(e.to_string().starts_with("cpu_memory_exceeded: the model needs "), "{setting}: {e}");
    }
    let all = file.and(json!({ "expertMemory": "all" }));
    assert_eq!(refusal(loaded(&bytes, takes - 1, &all)).kind, Kind::CpuMemoryExceeded);
    let few = file.and(json!({ "expertMemory": "7" }));
    let e = refusal(loaded(&bytes, u64::MAX, &few)).to_string();
    assert!(e.starts_with("cpu_memory_exceeded: expertMemory: 7 bytes of memory for experts are too few"), "{e}");
}

#[test]
fn a_size_needs_a_file_and_a_misspelled_setting_reads_nothing() {
    let (bytes, ..) = moe();
    let e = refusal(loaded(&bytes, u64::MAX, &json!({ "expertMemory": "1GiB" }))).to_string();
    assert!(e.starts_with("load_failed: expertMemory: a size needs modelPath too"), "{e}");
    let mut source = Streams::of(&[&bytes]);
    let e = refusal(load_from(&mut source, u64::MAX, &json!({ "expertMemory": "plenty" })));
    assert_eq!(e.to_string(), "load_failed: expertMemory=\"plenty\" is not auto, all or a size such as 24GiB");
    assert_eq!(source.read, 0);
}

/// The model of `bytes`, and its tensors to write again.
fn taken_apart(bytes: &[u8]) -> (GgufFile, Vec<TensorWrite>) {
    let whole = GgufFile::from_bytes("moe.gguf", bytes.to_vec()).unwrap();
    let part = |t: &bfi_gguf::TensorInfo| TensorWrite {
        name: t.name.clone(),
        dims: t.dims.clone(),
        ty: lookup_type(t.ggml_type).unwrap(),
        data: whole.tensor_bytes(&t.name).unwrap().to_vec(),
    };
    let tensors = whole.header().tensors.iter().map(part).collect();
    (whole, tensors)
}

/// The model of `bytes` in two files, and the first one's bytes.
fn in_two_files(bytes: &[u8]) -> (OnDisk, Vec<u8>) {
    let (whole, tensors) = taken_apart(bytes);
    let (first, second) = tensors.split_at(5);
    let files = write_split_gguf(&whole.header().metadata, &[first, second]).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let names = PartName::parse("moe-00001-of-00002.gguf").unwrap().names();
    for (name, bytes) in names.iter().zip(&files) {
        std::fs::write(dir.path().join(name), bytes).unwrap();
    }
    let path = dir.path().join(&names[0]);
    (OnDisk { _dir: dir, path }, files[0].clone())
}

#[test]
fn a_model_in_two_files_loads_by_the_path_of_its_first() {
    let (bytes, _, takes) = moe();
    let (file, first) = in_two_files(&bytes);
    let options = file.and(json!({}));
    let mut want = loaded(&bytes, takes, &json!({})).unwrap();
    for cap in [takes, takes - 1] {
        let mut split = loaded(&first, cap, &options).unwrap();
        assert_eq!(split.paged().is_some(), cap < takes);
        assert_eq!(logits(&mut split), logits(&mut want));
        want.model.rewind(0);
    }
    let e = refusal(loaded(&first, takes, &json!({}))).to_string();
    assert!(e.contains("the model is in 2 files"), "a stream has one of them: {e}");
}

#[test]
fn an_adapter_is_merged_into_a_model_read_from_its_file() {
    let bytes = toy::gguf();
    let file = OnDisk::new(&bytes);
    let adapter = write_f32_tensors(&[
        ("model.layers.0.self_attn.q_proj.lora_A.weight", vec![1, 128], vec![0.1; 128]),
        ("model.layers.0.self_attn.q_proj.lora_B.weight", vec![128, 1], vec![0.1; 128]),
    ]);
    let options = json!({ "loraAdapter": { "totalBytes": adapter.len(), "config": { "r": 1 } } });
    let mut streamed = load_from(&mut Streams::of(&[&adapter, &bytes]), u64::MAX, &options).unwrap();
    let mut source = Streams::of(&[&adapter, &bytes]);
    let mut read = load_from(&mut source, u64::MAX, &file.and(options)).unwrap();
    assert_eq!(source.skipped, 1, "the adapter's stream is read to its end");
    assert_eq!(read.info(), streamed.info());
    assert_eq!(read.lora.as_ref().map(|lora| lora.targets), Some(1));
    let merged = logits(&mut streamed);
    assert_eq!(logits(&mut read), merged);
    assert_ne!(logits(&mut loaded(&bytes, u64::MAX, &json!({})).unwrap()), merged, "the adapter changes the answer");
}

#[test]
fn regression_a_stream_that_fails_after_its_file_has_taken_over_fails_no_load() {
    // regression: its error ended the load, though nothing more was needed of it.
    struct Failing(Streams);
    impl ByteSource for Failing {
        async fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
            match self.0.next_chunk().await? {
                Some(chunk) => Ok(Some(chunk)),
                None => Err(error(Kind::LoadFailed, "stream errored: gone")),
            }
        }
    }
    let bytes = toy::gguf();
    let file = OnDisk::new(&bytes);
    let load = |options: &Value| {
        let mut source = Failing(Streams::of(&[&bytes]));
        block_on(load(&Device::Cpu, &HostProfile::native(GIB), &mut source, 0.0, &mut |_, _| (), LoadOptions::from_json(Some(options))))
    };
    load(&file.and(json!({}))).unwrap();
    assert!(refusal(load(&json!({}))).to_string().contains("gone"), "one that is needed does");
}

#[test]
fn regression_qwen3_prompt_groups_fit_beside_the_prefix_without_cutting_context() {
    let bytes = toy::gguf_of("qwen3", bfi_gguf::TYPE_Q4_K);
    let opts = json!({ "prefixCacheBudgetBytes": 0, "kvDtype": "f32" });
    let mut roomy = loaded(&bytes, 2 * GIB, &opts).unwrap();
    let mut tight = loaded(&bytes, roomy.takes, &opts).unwrap();
    let reserved = loaded(&bytes, roomy.takes + GIB, &json!({ "prefixCacheBudgetBytes": GIB, "kvDtype": "f32" })).unwrap();
    assert_eq!(roomy.model.prefill_group(), 32);
    assert_eq!(tight.model.prefill_group(), 4);
    assert_eq!(reserved.model.prefill_group(), 4);
    assert_eq!(roomy.info(), tight.info());
    let ids: Vec<u32> = (1..=67).collect();
    let run = |runner: &mut Runner, group| {
        let (lead, last) = bfi_models::prompt_groups(&ids, group);
        let s = match runner {
            Runner::Cpu(s, _) => s,
            #[cfg(feature = "webgpu")]
            Runner::Gpu(_) => unreachable!(),
        };
        s.rewind(0);
        for part in lead.chunks(group) {
            s.prefill(part).unwrap();
        }
        s.forward(last).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    let expected = run(&mut tight.model, 4);
    for group in [1, 8, 16, 32, ids.len()] {
        assert_eq!(run(&mut roomy.model, group), expected, "group {group}");
    }
}
