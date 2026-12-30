//! A model in several parts reads as the same model in one file, or is refused with the name
//! of the file that is wrong; and reads of a part of a tensor.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::split::split_keys;
use crate::writer::{write_gguf, write_split_gguf, TensorWrite};
use crate::{lookup_type, GgufError, GgufFile, MetaValue, ModelHeader, Result, TYPE_F32, TYPE_Q8_0};

/// The bytes of one Q8_0 block.
const BLOCK: u64 = 34;

/// Both ways to open a file.
const MODES: [fn(&Path) -> Result<GgufFile>; 2] = [mapped, windowed];

fn mapped(path: &Path) -> Result<GgufFile> {
    GgufFile::open(path)
}

fn windowed(path: &Path) -> Result<GgufFile> {
    GgufFile::open_windowed(path)
}

/// Five tensors, no two of the same bytes.
fn tensors() -> Vec<TensorWrite> {
    let shapes: [(&str, &[u64], u32); 5] =
        [("a", &[3], TYPE_F32), ("b", &[64, 3], TYPE_Q8_0), ("c", &[7], TYPE_F32), ("d", &[32], TYPE_Q8_0), ("e", &[5], TYPE_F32)];
    shapes.into_iter().zip(1..).map(|((name, dims, ty), seed)| {
        let ty = lookup_type(ty).unwrap();
        let len = ty.bytes_for_elems(dims.iter().product()).unwrap() as usize;
        // Small bytes, so that no float is NaN and all of them compare.
        let data = (0..len).map(|i| ((i * 7 + seed) % 60) as u8).collect();
        TensorWrite { name: name.into(), dims: dims.to_vec(), ty, data }
    }).collect()
}

/// An alignment other than the default, which only the first part has.
fn metadata() -> BTreeMap<String, MetaValue> {
    BTreeMap::from([
        ("general.alignment".to_string(), MetaValue::U32(64)),
        ("general.architecture".to_string(), MetaValue::String("qwen3".into())),
    ])
}

/// The model's parts: the first ones have `cuts` tensors each, the last one has the rest.
fn split(cuts: &[usize]) -> Vec<Vec<u8>> {
    let all = tensors();
    let mut rest = all.as_slice();
    let mut parts = Vec::new();
    for cut in cuts {
        let (part, after) = rest.split_at(*cut);
        parts.push(part);
        rest = after;
    }
    parts.push(rest);
    write_split_gguf(&metadata(), &parts).unwrap()
}

/// One part made by hand, with no metadata but its keys.
fn part(no: u16, count: u16, total: i32, tensors: &[TensorWrite]) -> Vec<u8> {
    write_gguf(&split_keys(no, count, total).into(), tensors).unwrap()
}

fn name(no: usize, count: usize) -> String {
    format!("m-{no:05}-of-{count:05}.gguf")
}

/// Write `files` as the parts of one model in `dir`; the first one's path.
fn write(dir: &Path, files: &[Vec<u8>]) -> PathBuf {
    for (no, bytes) in (1..).zip(files) {
        std::fs::write(dir.join(name(no, files.len())), bytes).unwrap();
    }
    dir.join(name(1, files.len()))
}

/// Why the model at `path` does not open; the same through every way to open it.
fn refusal(path: &Path) -> String {
    let why = ModelHeader::open(path).unwrap_err().to_string();
    for open in MODES {
        assert_eq!(open(path).err().expect("the file opened").to_string(), why);
    }
    why
}

#[test]
fn a_model_in_parts_reads_as_the_same_model_in_one_file() {
    let one = GgufFile::from_bytes("one.gguf", write_gguf(&metadata(), &tensors()).unwrap()).unwrap();
    // The last of these has a first part without tensors, as `--no-tensor-first-split` writes.
    for cuts in [&[2][..], &[1, 3], &[0]] {
        let dir = tempfile::tempdir().unwrap();
        let first = write(dir.path(), &split(cuts));
        let header = ModelHeader::open(&first).unwrap();
        assert_eq!(header.weight_bytes().unwrap(), one.header().weight_bytes().unwrap(), "{cuts:?}");
        for open in MODES {
            let file = open(&first).unwrap();
            assert_eq!(file.path, first);
            assert_eq!(file.header().architecture(), Some("qwen3"));
            assert_eq!(file.header().bytes_by_tensor().unwrap(), one.header().bytes_by_tensor().unwrap(), "{cuts:?}");
            for tensor in tensors() {
                let name = tensor.name.as_str();
                assert_eq!(file.tensor_info(name).unwrap().dims, tensor.dims);
                assert_eq!(file.tensor_type(name).unwrap().id, tensor.ty.id);
                // Scoped first: a persistent borrow maps the whole part, which later views use.
                file.with_tensor_bytes(name, |bytes| assert_eq!(bytes, tensor.data, "{cuts:?} {name}")).unwrap();
                assert_eq!(file.tensor_bytes(name).unwrap(), tensor.data, "{cuts:?} {name}");
                file.with_tensor_bytes(name, |bytes| assert_eq!(bytes, tensor.data, "{cuts:?} {name}")).unwrap();
                assert_eq!(file.dequant_f32(name).unwrap(), one.dequant_f32(name).unwrap());
            }
            assert!(matches!(file.tensor_bytes("f"), Err(GgufError::MissingTensor(name)) if name == "f"));
        }
    }
}

#[test]
fn a_part_that_is_wrong_is_refused_by_its_name() {
    let good = || split(&[2]);
    let all = tensors();
    let mut other_model = split_keys(1, 2, 5).to_vec();
    other_model.push(("general.architecture".into(), MetaValue::String("llama".into())));
    let other_model = write_gguf(&other_model.into_iter().collect(), &all[2..]).unwrap();
    let seconds = [
        (split(&[2, 1]).swap_remove(1), "it is a part of a model in 3 files, not in 2"),
        (part(1, 2, 3, &all[2..]), "it is a part of another model, of 3 tensors and not 5"),
        (other_model, "it is a part of another model, of architecture llama"),
        (good().swap_remove(0), "it is part 1, and by its name part 2"),
        (part(1, 2, 5, &all[1..4]), "the model has the tensor b twice"),
        (write_gguf(&BTreeMap::new(), &all[2..]).unwrap(), "it has no split.no"),
        (b"not a model at all, but long enough".to_vec(), "not a GGUF file (bad magic)"),
        (good()[1][..40].to_vec(), "unexpected end of GGUF data"),
    ];
    for (second, why) in seconds {
        let dir = tempfile::tempdir().unwrap();
        let first = write(dir.path(), &[good().swap_remove(0), second]);
        assert_eq!(refusal(&first), format!("{}: {why}", dir.path().join(name(2, 2)).display()));
    }

    let mut wrong_type = metadata();
    wrong_type.insert("split.count".into(), MetaValue::U32(2));
    let mut no_total = metadata();
    no_total.extend(split_keys(0, 2, 5));
    no_total.remove("split.tensors.count");
    let firsts = [
        (write_gguf(&wrong_type, &all[..2]).unwrap(), "its split.count has the wrong type"),
        (write_gguf(&no_total, &all[..2]).unwrap(), "it has no split.tensors.count"),
        (part(0, 2, 5, &all[..1]), "the model has 5 tensors by its split.tensors.count, and its 2 files have 4"),
    ];
    for (first, why) in firsts {
        let dir = tempfile::tempdir().unwrap();
        let first = write(dir.path(), &[first, good().swap_remove(1)]);
        assert_eq!(refusal(&first), format!("{}: {why}", first.display()));
    }
}

#[test]
fn a_model_is_opened_by_its_first_part_and_needs_all_of_them() {
    let dir = tempfile::tempdir().unwrap();
    let first = write(dir.path(), &split(&[2]));
    let second = dir.path().join(name(2, 2));
    let opens_first = format!("{}: it is part 2 of a model in 2 files; open m-00001-of-00002.gguf", second.display());
    assert_eq!(refusal(&second), opens_first);

    let renamed = dir.path().join("big.gguf");
    std::fs::copy(&first, &renamed).unwrap();
    let why = refusal(&renamed);
    assert!(why.starts_with(&format!("{}: the first of 2 files must be named", renamed.display())), "{why}");

    std::fs::remove_file(&second).unwrap();
    let missing = format!("{}: part 2 of the model's 2 files is missing", second.display());
    assert_eq!(refusal(&first), missing);
    // Bytes alone have no folder where the others could be.
    let alone = GgufFile::from_bytes(&first, std::fs::read(&first).unwrap());
    assert_eq!(alone.err().unwrap().to_string(), missing);
}

#[test]
fn a_model_in_one_file_looks_for_no_other() {
    let one = write_gguf(&metadata(), &tensors()).unwrap();
    // `split.count` of 1 is a whole model, whatever its file is called.
    let says_so = split(&[]).swap_remove(0);
    for bytes in [one, says_so] {
        let header = ModelHeader::from_bytes(&bytes).unwrap();
        let header = header.with_parts(Path::new("m.gguf"), |path| unreachable!("{path:?} was read")).unwrap();
        assert_eq!(header.tensors.len(), 5);
        assert_eq!(GgufFile::from_bytes("m.gguf", bytes).unwrap().tensor_bytes("e").unwrap(), tensors()[4].data);
    }
}

/// Join a first part without tensors, which claims 60,000 files with `total` tensors, to parts
/// of one tensor each, in headers of at most `limit` bytes together: why that is refused, and
/// how many parts were read.
fn endless(total: i32, limit: usize) -> (String, u16) {
    const COUNT: u16 = 60_000;
    let first = ModelHeader::from_bytes(&part(0, COUNT, total, &[])).unwrap();
    let mut read = 0;
    let joined = first.with_parts_within(limit, Path::new(&name(1, COUNT.into())), |_| {
        read += 1;
        let mut tensor = tensors().swap_remove(0);
        tensor.name = format!("t{read}");
        ModelHeader::from_bytes(&part(read, COUNT, total, &[tensor]))
    });
    (joined.unwrap_err().to_string(), read)
}

#[test]
fn regression_the_headers_of_all_the_parts_share_one_limit_and_one_count_of_tensors() {
    // regression: each part had a limit of its own, and the tensors were counted at the end.
    let (why, read) = endless(i32::MAX, 10_000);
    assert!(why.ends_with("the headers of the model's files up to this one take more than 10000 bytes"), "{why}");
    assert!((5..1000).contains(&read), "{read} parts read");
    let (why, read) = endless(3, usize::MAX);
    assert!(why.ends_with("the model has 3 tensors by its split.tensors.count, and its files up to this one have 4"), "{why}");
    assert_eq!(read, 4);
    assert_eq!(endless(-1, usize::MAX).1, 0, "no count of tensors is negative");
}

#[test]
fn regression_a_vocabulary_that_each_part_repeats_counts_once() {
    // regression: each part's metadata was added to the limit, though none of it is kept.
    const COUNT: u16 = 12;
    let part_no = |no: u16| {
        let mut meta = BTreeMap::from(split_keys(no, COUNT, i32::from(COUNT) - 1));
        meta.insert("words".into(), MetaValue::Array(vec![MetaValue::U8(1); 1000]));
        let mut tensor = tensors().swap_remove(0);
        tensor.name = format!("t{no}");
        ModelHeader::from_bytes(&write_gguf(&meta, &[tensor]).unwrap())
    };
    let one = part_no(1).unwrap().parsed_bytes();
    let joined = |limit| {
        let first = ModelHeader::from_bytes(&part(0, COUNT, i32::from(COUNT) - 1, &[])).unwrap();
        let mut no = 0;
        first.with_parts_within(limit, Path::new(&name(1, COUNT.into())), |_| {
            no += 1;
            part_no(no)
        })
    };
    assert_eq!(joined(one + one / 2).unwrap().tensors.len(), 11);
    assert!(joined(one).is_err(), "the part in hand counts whole, beside what is kept");
}

#[test]
fn a_parsed_header_is_measured_as_its_parse_counts_it() {
    let mut meta = metadata();
    let words = ["a", "longer"].map(|word| MetaValue::String(word.into()));
    meta.insert("words".into(), MetaValue::Array(words.into()));
    meta.insert("bytes".into(), MetaValue::Array(vec![MetaValue::U8(1); 9]));
    let bytes = write_gguf(&meta, &tensors()).unwrap();
    let size = ModelHeader::from_bytes(&bytes).unwrap().parsed_bytes();
    assert!(ModelHeader::from_bytes_within(&bytes, size).is_ok());
    assert!(matches!(ModelHeader::from_bytes_within(&bytes, size - 1), Err(GgufError::HeaderTooLarge { .. })));
}

/// The bytes at `start..end` of `name`, by a positioned read.
fn read(file: &GgufFile, name: &str, start: u64, end: u64) -> Result<Vec<u8>> {
    let mut out = vec![0xff; (end - start) as usize];
    file.read_tensor_range(name, start..end, &mut out)?;
    Ok(out)
}

/// Every tensor of `file`, whole and by pieces at and across block edges.
fn check_ranges(file: &GgufFile) {
    for tensor in tensors() {
        let len = tensor.data.len() as u64;
        let edges = (0..len).step_by(BLOCK as usize).map(|at| (at, (at + BLOCK).min(len)));
        let across = (BLOCK - 1..len).step_by(BLOCK as usize).map(|at| (at, (at + 2).min(len)));
        for (start, end) in [(0, len), (0, 0), (len, len), (len - 1, len)].into_iter().chain(edges).chain(across) {
            let slice = &tensor.data[start as usize..end as usize];
            assert_eq!(read(file, &tensor.name, start, end).unwrap(), slice, "{} {start}..{end}", tensor.name);
        }
    }
}

#[test]
fn a_range_of_a_tensor_reads_the_same_bytes_from_many_threads() {
    let dir = tempfile::tempdir().unwrap();
    let first = write(dir.path(), &split(&[2]));
    let whole = GgufFile::from_bytes("m.gguf", write_gguf(&metadata(), &tensors()).unwrap()).unwrap();
    let files = MODES.map(|open| open(&first).unwrap());
    for file in files.iter().chain([&whole]) {
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| (0..20).for_each(|_| check_ranges(file)));
            }
        });
    }
}

#[test]
fn a_range_the_tensor_does_not_have_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let file = GgufFile::open(write(dir.path(), &split(&[2]))).unwrap();
    // `d` has one block, and `e` follows it in the same file.
    #[allow(clippy::reversed_empty_ranges)]
    let wrong = [(0..BLOCK + 1, 35), (BLOCK..BLOCK + 1, 1), (u64::MAX - 1..u64::MAX, 1), (0..BLOCK, 33), (0..BLOCK, 35), (2..1, 0)];
    for (range, room) in wrong {
        let mut out = vec![7; room];
        let e = file.read_tensor_range("d", range.clone(), &mut out).unwrap_err();
        let expected = format!("tensor d has 34 bytes; asked for {}..{} into a buffer of {room}", range.start, range.end);
        assert_eq!(e.to_string(), expected);
        assert!(out.iter().all(|b| *b == 7), "{range:?} wrote to the buffer");
    }
    assert!(matches!(read(&file, "f", 0, 1), Err(GgufError::MissingTensor(_))));
}

#[test]
fn ranges_are_read_from_the_files_that_were_opened_whatever_their_paths_hold_now() {
    // Windows does not let a file be replaced while it is mapped.
    let modes = if cfg!(windows) { &MODES[1..] } else { &MODES[..] };
    for open in modes {
        let dir = tempfile::tempdir().unwrap();
        let first = write(dir.path(), &split(&[2]));
        let file = open(&first).unwrap();
        for no in [1, 2] {
            let path = dir.path().join(name(no, 2));
            std::fs::rename(&path, dir.path().join(format!("moved-{no}"))).unwrap();
            std::fs::write(&path, vec![0xee; 4096]).unwrap();
        }
        check_ranges(&file);
    }
}

#[test]
fn a_model_opened_again_is_the_same_files_whatever_their_paths_hold_now() {
    let dir = tempfile::tempdir().unwrap();
    let file = GgufFile::open_windowed(write(dir.path(), &split(&[2]))).unwrap();
    for no in [1, 2] {
        let path = dir.path().join(name(no, 2));
        std::fs::rename(&path, dir.path().join(format!("moved-{no}"))).unwrap();
        std::fs::write(&path, vec![0xee; 4096]).unwrap();
    }
    let again = [file.reopened().unwrap(), file.reopened().unwrap()];
    drop(file);
    std::thread::scope(|scope| {
        for file in &again {
            scope.spawn(move || check_ranges(file));
        }
    });
    assert!(again[0].header().metadata.is_empty(), "a vocabulary is not kept once per handle");
    check_ranges(&again[0].reopened().unwrap());
}

#[test]
fn the_header_bytes_are_the_first_files_up_to_its_tensors() {
    let dir = tempfile::tempdir().unwrap();
    let files = split(&[2]);
    let first = write(dir.path(), &files);
    let end = ModelHeader::from_bytes(&files[0]).unwrap().tensor_data_offset as usize;
    for open in MODES {
        assert_eq!(open(&first).unwrap().header_bytes().unwrap(), files[0][..end]);
    }
    let whole = write_gguf(&metadata(), &tensors()).unwrap();
    let end = ModelHeader::from_bytes(&whole).unwrap().tensor_data_offset as usize;
    assert_eq!(GgufFile::from_bytes("m.gguf", whole.clone()).unwrap().header_bytes().unwrap(), whole[..end]);
}

#[test]
fn a_model_given_as_bytes_has_no_file_to_open_again() {
    let file = GgufFile::from_bytes("m.gguf", write_gguf(&metadata(), &tensors()).unwrap()).unwrap();
    let why = file.reopened().err().expect("no file").to_string();
    assert!(why.contains("m.gguf was given as bytes"), "{why}");
}

#[test]
fn a_read_the_file_is_too_short_for_names_the_file_and_the_tensor() {
    let dir = tempfile::tempdir().unwrap();
    let file = GgufFile::open_windowed(write(dir.path(), &split(&[2]))).unwrap();
    let second = dir.path().join(name(2, 2));
    let cut = std::fs::OpenOptions::new().write(true).open(&second).unwrap();
    cut.set_len(cut.metadata().unwrap().len() - 1).unwrap();
    let e = read(&file, "e", 0, 20).unwrap_err();
    assert!(matches!(&e, GgufError::TensorRead { source, .. } if source.kind() == std::io::ErrorKind::UnexpectedEof), "{e}");
    assert!(e.to_string().starts_with(&format!("{}: tensor e: ", second.display())), "{e}");
    assert_eq!(read(&file, "e", 0, 19).unwrap(), tensors()[4].data[..19]);
}

#[test]
fn a_part_that_was_written_to_is_refused_and_the_others_are_not() {
    let dir = tempfile::tempdir().unwrap();
    let first = write(dir.path(), &split(&[2]));
    let second = dir.path().join(name(2, 2));
    // Older than the write below, whatever the file system's clock can tell apart.
    let on_disk = std::fs::OpenOptions::new().write(true).open(&second).unwrap();
    on_disk.set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(3600)).unwrap();
    drop(on_disk);

    let file = GgufFile::open_windowed(&first).unwrap();
    let again = file.reopened().unwrap();
    file.check_unchanged("e").unwrap();
    let len = std::fs::metadata(&second).unwrap().len() as usize;
    std::fs::write(&second, vec![0xee; len]).unwrap();
    for file in [&file, &again] {
        let e = file.check_unchanged("e").unwrap_err().to_string();
        assert_eq!(e, format!("{}: tensor e: the file has changed since the model was loaded; load the model again", second.display()));
        file.check_unchanged("a").unwrap();
    }
}
