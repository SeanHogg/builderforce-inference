//! Experts read from the file when they are needed, against the same experts all in memory, on
//! the toys of [`super::moe_fixtures`]. No test depends on how long anything takes.

use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Barrier;

use bfi_gguf::GgufFile;

use super::mla_fixtures::deepseek2;
use super::moe_fixtures::{MoeToy, N_EXPERT, N_USED};
use super::moe_tests::{bits, logits, TOKENS};
use super::*;
use crate::moe::{Expert, ExpertStore, PagedExperts, ResidentExperts, Room};
use crate::test_recording::Recording;
use crate::weights::WeightSource;

#[path = "lib_moe_paged_pressure_tests.rs"]
mod pressure;
#[path = "lib_moe_paged_reader_tests.rs"]
mod readers;
#[path = "lib_moe_paged_storage_tests.rs"]
mod storage;

/// Layers with experts of every toy.
const N_MOE_LAYER: u64 = 2;

fn toys() -> impl Iterator<Item = MoeToy> {
    let families: [fn() -> MoeToy; 3] = [MoeToy::qwen3moe, MoeToy::glm4moe, deepseek2];
    families.into_iter().flat_map(|toy| [toy(), toy().with_packed_experts()])
}

fn sizes(file: &GgufFile) -> ExpertSizes {
    ExpertSizes::of(file.header()).unwrap().expect("a model with experts")
}

/// The toy's file, not mapped: Windows lets nobody cut or replace a mapped one.
fn open(toy: &MoeToy) -> (tempfile::TempDir, GgufFile) {
    let (dir, file) = toy.open();
    let path = file.path.clone();
    drop(file);
    (dir, GgufFile::open_windowed(path).unwrap())
}

fn paged(toy: &MoeToy, file: &GgufFile, budget: u64) -> PagedExperts {
    paged_on(Arc::new(CpuBackend), toy, file, budget)
}

fn paged_on(backend: Arc<dyn Backend>, toy: &MoeToy, file: &GgufFile, budget: impl Into<ExpertBudget>) -> PagedExperts {
    let cfg = toy.family.parse(file.header()).unwrap();
    let (sizes, src) = (sizes(file), WeightSource::new(file, None));
    let room = Room::of(&sizes, budget).unwrap();
    PagedExperts::open(&src, backend, &cfg.moe.unwrap(), (cfg.base.n_layer, cfg.base.n_embd), &sizes, room).unwrap()
}

fn resident(toy: &MoeToy, file: &GgufFile) -> ResidentExperts {
    let cfg = toy.family.parse(file.header()).unwrap();
    ResidentExperts::load(&WeightSource::new(file, None), &CpuBackend, &cfg.moe.unwrap(), cfg.base.n_layer, cfg.base.n_embd).unwrap()
}

/// The file's bytes of each of an expert's projections.
fn bytes(expert: &Expert) -> [Vec<u8>; 3] {
    [&expert.gate, &expert.up, &expert.down].map(|t| match t.dtype {
        DType::F32 => bfi_gguf::le_bytes_of(t.as_f32().unwrap()),
        _ => t.packed_bytes().unwrap().to_vec(),
    })
}

#[test]
fn a_paged_model_gives_the_bits_of_the_one_in_memory_and_stays_in_its_budget() {
    for toy in toys() {
        let name = toy.family.name;
        let want = bits(&logits(toy.load().unwrap().as_ref(), TOKENS.len()));
        let (_dir, file) = open(&toy);
        let sizes = sizes(&file);
        let one_expert = sizes.token_bytes / N_USED as u64 / N_MOE_LAYER;
        for budget in [sizes.min_budget, sizes.total_bytes / 2, 2 * sizes.total_bytes] {
            for chunk in [TOKENS.len(), 1] {
                let what = format!("{name}, {budget} bytes, {chunk} tokens at once");
                let (model, experts) = load_model_paged(&file, Arc::new(CpuBackend), budget).unwrap();
                assert_eq!(bits(&logits(model.as_ref(), chunk)), want, "{what}");
                let used = experts.now();
                assert_eq!((used.budget_bytes, used.token_bytes), (budget, sizes.token_bytes), "{what}");
                assert!(used.held_bytes <= used.peak_bytes && used.peak_bytes <= budget, "{what}: {used:?}");
                assert_eq!(used.bytes_read, (used.asked - used.hits) * one_expert, "{what}: {used:?}");
                if chunk == TOKENS.len() {
                    // One pass: a layer asks for an expert once, however many tokens it has.
                    assert!(used.asked <= N_MOE_LAYER * N_EXPERT as u64, "{what}: {used:?}");
                    assert_eq!(used.hits, 0, "{what}: nothing was in memory");
                } else if budget == sizes.min_budget {
                    assert!(used.bytes_read > sizes.total_bytes, "{what}: experts went and came back: {used:?}");
                }
                assert_eq!(bits(&logits(model.as_ref(), chunk)), want, "{what}, again");
                if budget > sizes.total_bytes {
                    assert!(used.bytes_read <= sizes.total_bytes, "{what}: each expert is read once: {used:?}");
                    assert_eq!(experts.now().bytes_read, used.bytes_read, "{what}: all are in memory");
                }
            }
        }
    }
}

#[test]
fn a_paged_load_places_no_expert() {
    let toy = MoeToy::glm4moe().with_packed_experts();
    let (_dir, file) = open(&toy);
    let backend = Arc::new(Recording::new());
    let (model, experts) = load_model_paged(&file, backend.clone(), sizes(&file).min_budget).unwrap();
    // The experts alone are packed, so theirs are the only packed uploads.
    assert_eq!((backend.take_uploads().len(), experts.now().bytes_read), (0, 0));
    let mut state = model.new_state(4).unwrap();
    model.forward(&[1], &[0], &mut state).unwrap();
    assert_eq!(backend.take_uploads().len(), 3 * N_USED * N_MOE_LAYER as usize, "one token's experts");
    assert_eq!(experts.now().bytes_read, sizes(&file).token_bytes);
}

#[test]
fn the_sizes_are_those_of_the_layers_that_run() {
    // glm4moe has a dense layer first and an MTP block last, with an expert tensor of its own.
    let (_dir, file) = open(&MoeToy::glm4moe());
    let of = |name: &str| file.tensor_info(name).unwrap().nbytes().unwrap();
    let layers: u64 = [1, 2].iter().flat_map(|i| ["gate", "up", "down"].map(|p| of(&format!("blk.{i}.ffn_{p}_exps.weight")))).sum();
    let (n_expert, n_used) = (N_EXPERT as u64, N_USED as u64);
    let sizes = sizes(&file);
    assert_eq!((sizes.total_bytes, sizes.token_bytes), (layers, layers / n_expert * n_used));
    let largest_read = of("blk.1.ffn_up_exps.weight") / n_expert;
    // A read takes whole blocks of the file, more than the projection's own bytes.
    assert_eq!(sizes.min_budget, layers / 2 / n_expert * n_used + bfi_gguf::read_room(largest_read));
}

#[test]
fn a_budget_below_one_tokens_experts_is_refused_with_the_size_it_needs() {
    let (_dir, file) = open(&MoeToy::qwen3moe());
    let least = sizes(&file).min_budget;
    let load = |budget| load_model_paged(&file, Arc::new(CpuBackend), budget);
    let err = format!("{:#}", load(least - 1).err().expect("too few bytes"));
    assert!(err.contains(&format!("{} bytes of memory for experts are too few", least - 1)), "{err}");
    assert!(err.contains(&format!("need {least} bytes (1 MiB)")), "{err}");
    assert!(load(least).is_ok());
}

#[test]
fn a_model_without_experts_is_not_paged() {
    // One dense family of the shared decoder, and an architecture with a load of its own.
    for name in ["llama", "qwen3"] {
        let file = GgufFile::from_bytes("m.gguf", write_gguf(&super::family_tests::toy_meta(name, 1), &[]).unwrap()).unwrap();
        let err = format!("{:#}", load_model_paged(&file, Arc::new(CpuBackend), 1u64 << 30).err().expect("nothing to page"));
        assert!(err.ends_with(&format!("architecture '{name}': expert paging needs a mixture-of-experts model")), "{err}");
    }
}

#[test]
fn an_expert_in_use_stays_and_another_waits_for_room() {
    let toy = MoeToy::qwen3moe();
    let (_dir, file) = open(&toy);
    let store = paged(&toy, &file, sizes(&file).min_budget);
    assert_eq!([0, 1, 2].map(|layer| store.capacity(layer)), [N_USED, N_USED, 0]);
    let kept = store.get(0, &[0]).unwrap();
    for expert in 1..N_EXPERT as u32 {
        drop(store.get(1, &[expert]).unwrap());
    }
    let reads = store.stats().now().bytes_read;
    assert!(Arc::ptr_eq(&kept[0], &store.get(0, &[0]).unwrap()[0]), "the oldest, and in use");
    assert_eq!(store.stats().now().bytes_read, reads);

    let both = store.get(0, &[0, 1]).unwrap();
    std::thread::scope(|scope| {
        let waits = scope.spawn(|| store.get(0, &[2, 3]).map(|got| got.len()));
        while store.refused() == 0 {
            assert!(!waits.is_finished(), "it did not wait");
            std::thread::yield_now();
        }
        drop((kept, both));
        assert_eq!(waits.join().unwrap().unwrap(), 2);
    });
    let err = store.get(0, &[0, 1, 2]).err().expect("three do not fit").to_string();
    assert_eq!(err, "blk.0: 3 experts asked for at once, with room for 2");
}

#[test]
fn experts_make_room_for_a_conversation_and_take_it_back() {
    let toy = MoeToy::qwen3moe();
    let (_dir, file) = open(&toy);
    let sizes = sizes(&file);
    let budget = 2 * sizes.total_bytes;
    let store = paged(&toy, &file, budget);
    let all: Vec<u32> = (0..N_EXPERT as u32).collect();
    let read_all = || [0, 1].map(|layer| drop(store.get(layer, &all).unwrap()));
    read_all();
    assert!(store.stats().now().held_bytes >= sizes.total_bytes);

    store.stats().give_up(u64::MAX);
    assert_eq!([0, 1].map(|layer| store.capacity(layer)), [N_USED; 2], "one token's experts of a layer always run");
    drop(store.get(0, &[0, 1]).unwrap());
    let shrunk = store.stats().now();
    assert!(shrunk.held_bytes <= shrunk.budget_bytes && shrunk.budget_bytes < budget, "{shrunk:?}");
    // Seen the capacity before it shrank: served all the same, and the memory is given up after.
    assert_eq!(store.get(1, &all).unwrap().len(), N_EXPERT);
    drop(store.get(0, &[0]).unwrap());
    assert!(store.stats().now().held_bytes <= shrunk.budget_bytes);

    store.stats().give_up(0);
    assert_eq!(store.capacity(1), N_EXPERT);
    read_all();
    let used = store.stats().now();
    assert!(used.budget_bytes == budget && used.held_bytes >= sizes.total_bytes, "{used:?}");
}

#[test]
fn one_read_serves_every_caller_that_wants_the_expert() {
    let toy = MoeToy::qwen3moe();
    let (_dir, file) = open(&toy);
    let store = paged(&toy, &file, 2 * sizes(&file).total_bytes);
    let (callers, start) = (8, Barrier::new(8));
    let got: Vec<Arc<Expert>> = std::thread::scope(|scope| {
        let ask = || {
            start.wait();
            store.get(1, &[3]).unwrap().remove(0)
        };
        let asked: Vec<_> = (0..callers).map(|_| scope.spawn(ask)).collect();
        asked.into_iter().map(|caller| caller.join().unwrap()).collect()
    });
    assert!(got.iter().all(|expert| Arc::ptr_eq(expert, &got[0])));
    let used = store.stats().now();
    assert_eq!((used.asked, used.hits), (callers, callers - 1));
    assert_eq!(used.bytes_read, sizes(&file).total_bytes / N_MOE_LAYER / N_EXPERT as u64);
}

#[test]
fn many_callers_in_the_least_budget_get_the_files_bytes() {
    let toy = MoeToy::qwen3moe().with_packed_experts();
    let (_dir, file) = open(&toy);
    let (all, budget) = (resident(&toy, &file), sizes(&file).min_budget);
    let store = paged(&toy, &file, budget);
    std::thread::scope(|scope| {
        for caller in 0..4u32 {
            let (all, store) = (&all, &store);
            scope.spawn(move || {
                for step in 0..40u32 {
                    let layer = (step % 2) as usize;
                    let experts = [(caller + step) % N_EXPERT as u32, (caller + step + 2) % N_EXPERT as u32];
                    let (got, want) = (store.get(layer, &experts).unwrap(), all.get(layer, &experts).unwrap());
                    assert!(got.iter().zip(&want).all(|(got, want)| bytes(got) == bytes(want)), "blk.{layer} {experts:?}");
                }
            });
        }
    });
    assert!(store.stats().now().peak_bytes <= budget);
}

#[test]
fn a_read_that_fails_names_the_tensor_and_the_next_request_reads_again() {
    let toy = MoeToy::qwen3moe();
    let (_dir, file) = open(&toy);
    let want = bytes(&resident(&toy, &file).get(1, &[4]).unwrap()[0]);
    let store = paged(&toy, &file, sizes(&file).min_budget);
    // The last tensor is blk.1's down projections, and its last bytes are expert 4's.
    let path: PathBuf = file.path.clone();
    let whole = std::fs::read(&path).unwrap();
    let modified = std::fs::metadata(&path).unwrap().modified().unwrap();
    let kept = whole.len() - 4096;
    let mut on_disk = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    on_disk.set_len(kept as u64).unwrap();

    let err = format!("{:#}", store.get(1, &[3, 4]).err().expect("the file is cut"));
    assert!(err.contains(&path.display().to_string()) && err.contains("tensor blk.1.ffn_"), "{err}");
    assert!(store.get(1, &[3]).is_err(), "a file that was written to gives no expert, not even one that is all there");
    assert!(store.get(1, &[4]).is_err(), "never zeros");

    on_disk.seek(SeekFrom::Start(kept as u64)).unwrap();
    on_disk.write_all(&whole[kept..]).unwrap();
    on_disk.sync_all().unwrap();
    // The very file that was opened, by all that is compared.
    on_disk.set_modified(modified).unwrap();
    drop(on_disk);
    assert!(bytes(&store.get(1, &[4]).unwrap()[0]) == want, "read again, whole");
}

#[test]
fn regression_another_file_written_over_the_model_gives_no_experts() {
    // regression: `cp other.gguf model.gguf` gave the other file's bytes as experts.
    let toy = MoeToy::qwen3moe();
    let (_dir, file) = open(&toy);
    let path: PathBuf = file.path.clone();
    drop(file);
    // Older than the write below, whatever the file system's clock can tell apart.
    let on_disk = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    on_disk.set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(3600)).unwrap();
    drop(on_disk);
    let file = GgufFile::open_windowed(&path).unwrap();
    let store = paged(&toy, &file, 2 * sizes(&file).total_bytes);
    store.get(0, &[0]).unwrap();

    let len = std::fs::metadata(&path).unwrap().len() as usize;
    std::fs::write(&path, vec![0x11; len]).unwrap();
    let err = format!("{:#}", store.get(0, &[1]).err().expect("another file's bytes"));
    assert!(err.starts_with(&path.display().to_string()) && err.contains("the file has changed since the model was loaded"), "{err}");
    store.get(0, &[0]).expect("read before the change");
}

#[test]
fn experts_come_from_the_file_that_was_opened_whatever_its_path_holds_now() {
    let toy = MoeToy::qwen3moe();
    let (dir, file) = open(&toy);
    let all = resident(&toy, &file);
    let store = paged(&toy, &file, sizes(&file).min_budget);
    let path = file.path.clone();
    drop(file);
    std::fs::rename(&path, dir.path().join("moved")).unwrap();
    std::fs::write(&path, vec![0xee; 1 << 20]).unwrap();
    for expert in 0..N_EXPERT as u32 {
        let (got, want) = (store.get(1, &[expert]).unwrap(), all.get(1, &[expert]).unwrap());
        assert!(bytes(&got[0]) == bytes(&want[0]), "expert {expert}");
    }
}

#[test]
fn an_expert_the_model_does_not_have_is_an_error() {
    let toy = MoeToy::glm4moe();
    let (_dir, file) = open(&toy);
    let store = paged(&toy, &file, sizes(&file).min_budget);
    let refusal = |layer, expert| store.get(layer, &[expert]).err().expect("no such expert").to_string();
    assert_eq!(refusal(1, N_EXPERT as u32), "blk.1 has no expert 5");
    assert_eq!((refusal(0, 0), store.capacity(0)), ("blk.0 has no experts".into(), 0), "a dense layer");
}
