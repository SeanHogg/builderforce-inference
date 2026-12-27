//! Test support for the cost tests: counters of the work a decode step or a store scan does, a
//! seeded generator for the differential tests, and the before/after timing table.
//! Compiled only for tests; no test gates on wall time.

use std::cell::Cell;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use bfi_gguf::{MetaValue, ModelHeader};

use crate::byte_level;
use crate::sample::Rng;
use crate::tokenize::Tokenizer;

/// What a decode step, or a store scan, spends its time on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Work {
    /// Reply or piece bytes read by a constraint, tool-call or marker scan.
    Scanned,
    /// Distinct token ids looked up in the logits for an id-union grammar.
    AllowedId,
    /// Vocabulary pieces decoded.
    Decoded,
    /// Candidate comparisons by top-k / top-p.
    Compared,
    /// History tokens looked at by the penalties.
    Penalised,
    /// n-gram positions compared or indexed by prompt lookup.
    Looked,
    /// Calls to the file system by the model store (a directory's listing is one).
    FsCall,
    /// Tenant artifact directories resolved.
    ArtifactDir,
    /// Model or repo names looked at while looking for one.
    ModelName,
}

const KINDS: usize = 9;

thread_local! {
    static COUNTS: [Cell<u64>; KINDS] = const { [const { Cell::new(0) }; KINDS] };
}

pub(crate) fn add(kind: Work, n: usize) {
    COUNTS.with(|c| c[kind as usize].set(c[kind as usize].get() + n as u64));
}

/// The `kind` work `f` does on this thread.
pub(crate) fn count<R>(kind: Work, f: impl FnOnce() -> R) -> (R, u64) {
    let read = || COUNTS.with(|c| c[kind as usize].get());
    let before = read();
    let r = f();
    (r, read() - before)
}

/// Seeded draws for randomised tests.
pub(crate) struct Gen(Rng);

impl Gen {
    pub(crate) fn new(seed: u64) -> Self {
        Self(Rng(seed))
    }

    /// Uniform in `0..n` (`n` up to 2^24).
    pub(crate) fn below(&mut self, n: usize) -> usize {
        (self.0.f32() as f64 * n as f64) as usize
    }

    pub(crate) fn unit(&mut self) -> f32 {
        self.0.f32()
    }

    pub(crate) fn pick<'a, T>(&mut self, of: &'a [T]) -> &'a T {
        &of[self.below(of.len())]
    }
}

/// Print the median and range of 10 interleaved runs of `before` and `after`.
pub(crate) fn time_pairs(name: &str, mut before: impl FnMut(), mut after: impl FnMut()) {
    fn timed(f: &mut dyn FnMut()) -> Duration {
        let t = Instant::now();
        f();
        t.elapsed()
    }
    let (mut a, mut b) = (Vec::new(), Vec::new());
    timed(&mut after);
    for _ in 0..10 {
        a.push(timed(&mut before));
        b.push(timed(&mut after));
    }
    let show = |v: &mut Vec<Duration>| {
        v.sort();
        let us = |d: Duration| d.as_secs_f64() * 1e6;
        format!("{:.1} us [{:.1}..{:.1}]", (us(v[4]) + us(v[5])) / 2.0, us(v[0]), us(v[9]))
    };
    println!("TIMING {name}: before {} | after {}", show(&mut a), show(&mut b));
}

/// A tokenizer whose token `i` decodes to exactly `tokens[i]`, half characters included.
pub(crate) fn byte_tokenizer(tokens: &[Vec<u8>]) -> Tokenizer {
    static ALPHABET: OnceLock<[char; 256]> = OnceLock::new();
    let alphabet = ALPHABET.get_or_init(|| {
        let mut alphabet = ['\0'; 256];
        for c in (0..0x144).filter_map(char::from_u32) {
            let mut byte = Vec::new();
            byte_level::decode_into(c.encode_utf8(&mut [0; 4]), &mut byte);
            // ASCII outside the alphabet (a space, say) also decodes to one byte: itself.
            let in_alphabet = !c.is_ascii() || byte_level::encode_bytes(c.encode_utf8(&mut [0; 4])).eq([c]);
            if let ([b], true) = (&byte[..], in_alphabet) {
                alphabet[*b as usize] = c;
            }
        }
        alphabet
    });
    let vocab = tokens.iter().map(|t| MetaValue::String(t.iter().map(|&b| alphabet[b as usize]).collect()));
    let metadata = [
        ("tokenizer.ggml.model".to_string(), MetaValue::String("gpt2".into())),
        ("tokenizer.ggml.tokens".to_string(), MetaValue::Array(vocab.collect())),
    ];
    let header = ModelHeader {
        version: 3,
        alignment: 32,
        metadata: metadata.into(),
        tensors: Vec::new(),
        tensor_data_offset: 0,
        index: Default::default(),
    };
    Tokenizer::from_header(&header).expect("a vocabulary is all a byte-level tokenizer needs")
}

/// `text` cut into random tokens of 1 to `longest` bytes, anywhere.
pub(crate) fn cut(g: &mut Gen, text: &[u8], longest: usize) -> Vec<Vec<u8>> {
    let mut rest = text;
    let mut tokens = Vec::new();
    while !rest.is_empty() {
        let (token, after) = rest.split_at((g.below(longest) + 1).min(rest.len()));
        tokens.push(token.to_vec());
        rest = after;
    }
    tokens
}
