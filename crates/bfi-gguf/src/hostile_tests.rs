//! Hand-written files of many tensors, placed in one pass; and files that lie about their
//! counts, lengths, nesting and tensor places: each is an error, never an abort, an endless
//! read or a wrong tensor.

use crate::error::length;
use crate::{GgufError, GgufFile, MetaValue, ModelHeader, TensorInfo, TensorStream, TYPE_F32};

/// A GGUF of F32 tensors `(name, dims, offset)`, then `data` zero bytes.
pub(crate) fn file(tensors: &[(&str, &[u64], u64)], data: usize) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend([tensors.len() as u64, 0].map(u64::to_le_bytes).concat());
    for (name, dims, offset) in tensors {
        out.extend((name.len() as u64).to_le_bytes());
        out.extend(name.as_bytes());
        out.extend((dims.len() as u32).to_le_bytes());
        out.extend(dims.iter().flat_map(|d| d.to_le_bytes()));
        out.extend(TYPE_F32.to_le_bytes());
        out.extend(offset.to_le_bytes());
    }
    out.resize(out.len().next_multiple_of(32) + data, 0);
    out
}

/// What a stream says of `bytes`, arriving at once.
fn stream(bytes: &[u8]) -> Result<Vec<String>, GgufError> {
    Ok(TensorStream::new().push(bytes)?.into_iter().map(|t| t.info.name).collect())
}

/// `n` tensors of one float each, back to back, and their names.
pub(crate) fn floats(n: usize) -> (Vec<String>, Vec<u8>) {
    let names: Vec<String> = (0..n).map(|i| format!("blk.{i}.w")).collect();
    let tensors: Vec<(&str, &[u64], u64)> = names.iter().enumerate().map(|(i, name)| (name.as_str(), [1].as_slice(), 4 * i as u64)).collect();
    let bytes = file(&tensors, 4 * n);
    (names, bytes)
}

#[test]
fn placing_streamed_tensors_takes_a_step_for_each_and_one_for_each_chunk() {
    for n in [100, 1_000, 10_000] {
        let (names, bytes) = floats(n);
        let mut s = TensorStream::new();
        let mut out = Vec::new();
        let chunks = bytes.chunks(4096);
        // Every chunk may end inside a tensor, which then takes one more step.
        let most = n + 2 * chunks.len();
        for chunk in chunks {
            out.extend(s.push(chunk).unwrap().into_iter().map(|t| t.info.name));
        }
        out.extend(s.flush_header().unwrap().into_iter().map(|t| t.info.name));
        assert_eq!(out, names);
        assert!(s.steps <= most, "{n} tensors: {} steps, at most {most}", s.steps);
    }
}

/// A header whose one value is an array nested `depth` deep.
fn nested(depth: usize) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend([0u64, 1, 1].map(u64::to_le_bytes).concat());
    out.push(b'k');
    out.extend(9u32.to_le_bytes()); // the value is an array:
    for level in 1..=depth {
        let elem = if level == depth { 0u32 } else { 9 }; // of one u8, or of one array
        out.extend(elem.to_le_bytes());
        out.extend(1u64.to_le_bytes());
    }
    out.push(7);
    out
}

#[test]
fn regression_deeply_nested_metadata_arrays_are_refused_not_a_stack_overflow() {
    // regression: 20,000 levels (240 KB) overflowed the stack, which aborts the process.
    let err = ModelHeader::from_bytes(&nested(20_000)).unwrap_err();
    assert!(matches!(&err, GgufError::Corrupt(why) if why.contains("nested")), "{err}");
    let mut four = ModelHeader::from_bytes(&nested(4)).unwrap().metadata.remove("k").unwrap();
    for _ in 0..4 {
        let MetaValue::Array(items) = four else { panic!("{four:?}") };
        four = items.into_iter().next().unwrap();
    }
    assert_eq!(four, MetaValue::U8(7));
    assert!(matches!(ModelHeader::from_bytes(&nested(5)), Err(GgufError::Corrupt(_))));
}

#[test]
fn regression_a_parsed_list_keeps_no_spare_room() {
    // regression: with the reservation capped, a list grew by doubling and kept the spare:
    // a 152k-token vocabulary held 10 MB it never used for as long as the header lived.
    for n in [1_000, 10_000, 100_000] {
        let list = MetaValue::Array((0..n).map(MetaValue::I32).collect());
        let bytes = crate::writer::write_gguf(&[("k".to_string(), list)].into(), &[]).unwrap();
        let header = ModelHeader::from_bytes(&bytes).unwrap();
        let MetaValue::Array(items) = &header.metadata["k"] else { panic!("an array") };
        assert_eq!((items.len(), items.capacity()), (n as usize, n as usize));
    }
}

/// A header whose one value, under the key `k`, is `value`.
fn one_value(value: MetaValue) -> Vec<u8> {
    crate::writer::write_gguf(&[("k".to_string(), value)].into(), &[]).unwrap()
}

#[test]
fn regression_values_that_take_far_more_memory_than_file_are_refused() {
    // regression: a header of 128 MB, all one list of u8, was parsed into 4 GB.
    const LIMIT: usize = 100_000;
    let refused = |bytes: &[u8]| matches!(ModelHeader::from_bytes_within(bytes, LIMIT), Err(GgufError::HeaderTooLarge { limit: LIMIT }));
    let list = |n: usize| MetaValue::Array(vec![MetaValue::U8(7); n]);
    let most = LIMIT / size_of::<MetaValue>();
    assert!(!refused(&one_value(list(most - 10))), "room for the key");
    let over = one_value(list(most + 100));
    assert!(refused(&over));
    assert!(refused(&over[..over.len() - 90]), "before the whole of it has arrived");
    // Lists in lists, and bytes that are no text (each is read as a character of three).
    assert!(refused(&one_value(MetaValue::Array(vec![list(100); 100]))));
    let mut text = one_value(MetaValue::String("x".repeat(LIMIT / 2)));
    assert!(!refused(&text));
    text.iter_mut().filter(|b| **b == b'x').for_each(|b| *b = 0xFF);
    assert!(refused(&text));
}

#[test]
fn a_text_is_read_as_its_lossy_utf8_and_charged_for_that() {
    let cases: [&[u8]; 8] =
        [b"", b"plain", "h\u{e9}\u{4e16}".as_bytes(), b"\xFF", b"\xFF\xFFa", b"a\xC3", b"\xE4\xB8(\xE4\xB8\x96", b"\xF0\x9F\x98"];
    for raw in cases {
        let mut bytes = one_value(MetaValue::String("x".repeat(raw.len())));
        let at = 24 + 8 + 1 + 4 + 8; // the head, the key and its length, the type, the text's length
        bytes[at..at + raw.len()].copy_from_slice(raw);
        let text = String::from_utf8_lossy(raw).into_owned();
        let all = PAIR + text.len();
        let header = ModelHeader::from_bytes_within(&bytes, all).unwrap();
        assert_eq!(header.metadata["k"], MetaValue::String(text), "{raw:?}");
        assert!(matches!(ModelHeader::from_bytes_within(&bytes, all - 1), Err(GgufError::HeaderTooLarge { .. })), "{raw:?}");
    }
}

#[test]
fn the_largest_vocabulary_stays_far_below_the_limit() {
    const TOKENS: usize = 262_144;
    let texts = |n: usize| MetaValue::Array((0..n).map(|i| MetaValue::String(format!("tok{i:06} en{i:06}"))).collect());
    let meta = [
        ("tokenizer.ggml.tokens".to_string(), texts(TOKENS)),
        ("tokenizer.ggml.scores".to_string(), MetaValue::Array(vec![MetaValue::F32(0.0); TOKENS])),
        ("tokenizer.ggml.token_type".to_string(), MetaValue::Array(vec![MetaValue::I32(1); TOKENS])),
        ("tokenizer.ggml.merges".to_string(), texts(2 * TOKENS)),
    ];
    let bytes = crate::writer::write_gguf(&meta.into(), &[]).unwrap();
    assert!(ModelHeader::from_bytes_within(&bytes, crate::header_cursor::MAX_PARSED_BYTES / 8).is_ok());
}

#[test]
fn a_huge_count_reserves_nothing_and_is_truncated() {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend([u64::MAX >> 1, 0].map(u64::to_le_bytes).concat());
    assert!(matches!(ModelHeader::from_bytes(&bytes), Err(GgufError::Truncated)));
}

/// A header with one list, that says it has `count` items, and `bytes` zero bytes for them:
/// of values of type `ty` under the key `k`, or of tensors.
fn list_of(ty: Option<u32>, count: usize, bytes: usize) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    match ty {
        Some(ty) => {
            out.extend([0u64, 1, 1].map(u64::to_le_bytes).concat());
            out.push(b'k');
            out.extend([9, ty].map(u32::to_le_bytes).concat());
            out.extend((count as u64).to_le_bytes());
        }
        None => out.extend([count as u64, 0].map(u64::to_le_bytes).concat()),
    }
    out.resize(out.len() + bytes, 0);
    out
}

/// What the pair of a value and its key `k` is charged.
const PAIR: usize = size_of::<(String, MetaValue)>() + 1;

#[test]
fn a_list_has_room_for_the_items_its_bytes_could_be_and_no_more() {
    // Every type of value with the fewest bytes one takes, and a tensor's.
    let values = [(0, 1), (1, 1), (2, 2), (3, 2), (4, 4), (5, 4), (6, 4), (7, 1), (8, 8), (9, 12), (10, 8), (11, 8), (12, 8)];
    let values = values.map(|(ty, least)| (Some(ty), least, size_of::<MetaValue>(), PAIR));
    for (ty, least, size, pair) in values.into_iter().chain([(None, 24, size_of::<TensorInfo>(), 0)]) {
        for n in [1, 2, 1_000, 1_025] {
            let header = ModelHeader::from_bytes(&list_of(ty, n, n * least)).unwrap();
            let room = match header.metadata.get("k") {
                Some(MetaValue::Array(items)) => (items.len(), items.capacity()),
                _ => (header.tensors.len(), header.tensors.capacity()),
            };
            assert_eq!(room, (n, n), "{ty:?}");
            // The room is charged before it is made. A count of one more gets no more.
            let within = |count, limit| ModelHeader::from_bytes_within(&list_of(ty, count, n * least), limit);
            let all = pair + n * size;
            assert!(within(n, all).is_ok(), "{ty:?}");
            assert!(matches!(within(n + 1, all), Err(GgufError::Truncated)), "{ty:?}");
            assert!(matches!(within(n, all - 1), Err(GgufError::HeaderTooLarge { .. })), "{ty:?}");
        }
    }
}

#[test]
fn a_list_of_an_unknown_type_is_refused_before_it_has_room() {
    let err = ModelHeader::from_bytes_within(&list_of(Some(13), 1_000, 1_000), PAIR).unwrap_err();
    assert!(matches!(err, GgufError::UnknownValueType(13)), "{err}");
}

#[test]
fn regression_a_length_past_the_platform_is_an_error_not_its_low_bits() {
    // regression: `as usize` on wasm32 read a length of 2^32 + 5 as 5.
    assert_eq!(length::<u32>(5).unwrap(), 5);
    assert!(matches!(length::<u32>((1 << 32) + 5), Err(GgufError::Corrupt(_))));
}

#[test]
fn regression_a_tensor_of_impossible_size_is_an_error() {
    // 2^60 floats are 2^62 bytes: a length that adds up, and memory nothing has.
    let huge = file(&[("w", &[1 << 60], 0)], 64);
    assert!(matches!(stream(&huge), Err(GgufError::Io(e)) if e.kind() == std::io::ErrorKind::OutOfMemory));
    assert!(matches!(GgufFile::from_bytes("m", huge).unwrap().tensor_bytes("w"), Err(GgufError::Truncated)));
    // A product past 64 bits (it wrapped to 0) does not parse.
    let wraps = file(&[("w", &[1 << 32, 1 << 32], 0)], 64);
    assert!(matches!(ModelHeader::from_bytes(&wraps), Err(GgufError::Corrupt(_))));
    assert!(ModelHeader::from_bytes(&file(&[("w", &[1 << 63], 0)], 64)).unwrap().weight_bytes().is_err(), "bytes past 64 bits");
}

#[test]
fn regression_a_tensor_past_the_end_of_any_file_is_an_error() {
    let far = file(&[("w", &[4], u64::MAX - 8)], 64);
    assert!(matches!(stream(&far), Err(GgufError::Corrupt(_))));
    assert!(matches!(GgufFile::from_bytes("m", far).unwrap().tensor_bytes("w"), Err(GgufError::Corrupt(_))));
}

#[test]
fn regression_tensors_that_share_bytes_are_refused_by_name() {
    // regression: the second one's `end - pos` went below zero.
    for second in [0, 8] {
        let err = stream(&file(&[("a", &[4], 0), ("b", &[4], second)], 64)).unwrap_err().to_string();
        assert!(err.contains("a and b overlap") || err.contains("b and a overlap"), "{err}");
    }
    assert_eq!(stream(&file(&[("b", &[4], 16), ("a", &[4], 0)], 64)).unwrap(), ["a", "b"], "touching is not sharing");
    assert_eq!(stream(&file(&[("a", &[4], 0), ("none", &[0], 0)], 64)).unwrap(), ["none", "a"], "nor is an empty tensor");
}

/// The dims of the one tensor of a header that gives it `dims`.
fn parsed_dims(dims: &[u64]) -> Result<Vec<u64>, GgufError> {
    Ok(ModelHeader::from_bytes(&file(&[("w", dims, 0)], 64))?.tensors.remove(0).dims)
}

#[test]
fn regression_dims_padded_with_ones_are_the_tensors_own() {
    // regression: ggml's writer pads every tensor to four dims since llama.cpp b13341, and the
    // outer 1s were read as the shape.
    let cases: [(&[u64], &[u64]); 12] = [
        (&[8, 4, 1, 1], &[8, 4]),
        (&[8, 4], &[8, 4]),
        // A matrix of one row, a vector, and the vector padded: the same values in one row.
        (&[8, 1], &[8]),
        (&[8], &[8]),
        (&[8, 1, 1, 1], &[8]),
        // All 1: one dim is kept.
        (&[1], &[1]),
        (&[1, 1, 1, 1], &[1]),
        // No dims are one value, as ggml reads them.
        (&[], &[1]),
        // A 1 before a larger dim is the shape's.
        (&[4, 1, 8], &[4, 1, 8]),
        (&[4, 1, 8, 1], &[4, 1, 8]),
        (&[1, 8, 1, 1], &[1, 8]),
        // An empty tensor stays empty.
        (&[0, 1, 1, 1], &[0]),
    ];
    for (written, own) in cases {
        assert_eq!(parsed_dims(written).unwrap(), own, "{written:?}");
    }
}

#[test]
fn a_malformed_tensors_dims_are_checked_before_its_padding_is_dropped() {
    let corrupt = |dims: &[u64], why: &str| {
        let e = parsed_dims(dims).unwrap_err();
        assert!(matches!(&e, GgufError::Corrupt(said) if said.contains(why)), "{dims:?}: {e}");
    };
    corrupt(&[8, 1, 1, 1, 1], "5 dims");
    corrupt(&[1; 5], "5 dims");
    // The message has the dims as they are in the file.
    corrupt(&[1 << 32, 1 << 32, 1, 1], "[4294967296, 4294967296, 1, 1]");
    corrupt(&[1 << 32, 1, 1 << 32, 1], "[4294967296, 1, 4294967296, 1]");
}
