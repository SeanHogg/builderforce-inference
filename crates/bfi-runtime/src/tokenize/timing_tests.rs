//! Before/after encode timings, printed and never asserted:
//!
//! ```sh
//! cargo test --release -p bfi-runtime --lib tokenize::timing -- --ignored --nocapture --test-threads 1
//! ```
//!
//! "Before" is [`super::reference`]. The vocab is trained here on this crate's sources and
//! a Chinese sample, byte-level with the Qwen pre-tokenizer and 26 `<|…|>` specials.

use super::reference::{Reference, Vocab};
use super::*;
use crate::sample::Rng;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

const PAIRS: usize = 10;
const MERGES: usize = 3_000;

const CHAT: &str = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n\
    Can you explain why this function returns the wrong value for empty input?<|im_end|>\n<|im_start|>assistant\n";

/// `len` bytes of this crate's source.
fn source(len: usize) -> String {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tokenize");
    let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    let all: String = files.iter().map(|f| std::fs::read_to_string(f).unwrap()).collect();
    let mut text = all.repeat(len / all.len() + 1);
    text.truncate((0..=len).rev().find(|&i| text.is_char_boundary(i)).unwrap());
    text
}

/// `len` bytes of Chinese characters with no space or punctuation.
fn unspaced(len: usize) -> String {
    let mut rng = Rng(7);
    (0..len / 3)
        .map(|_| {
            // Squared: low code points are common, as in real text.
            let x = rng.f32();
            char::from_u32(0x4E00 + (x * x * 600.0) as u32).unwrap()
        })
        .collect()
}

/// A byte-level BPE vocab trained on `corpus`.
fn train(corpus: &str) -> Vocab {
    let mut v = Vocab { model: Some("gpt2"), pre: "qwen2", ..Vocab::default() };
    (0..=0x7Fu8).for_each(|b| v.push(byte_level::encode_bytes(&char::from(b).to_string()).collect::<String>(), 1, 0.0));
    // Every byte 0x80..=0xFF occurs in some character's UTF-8 or is never needed.
    for c in ('\u{80}'..'\u{800}').chain('\u{800}'..'\u{FFFF}').chain(['\u{10000}', '\u{40000}', '\u{100000}']) {
        for t in byte_level::encode_bytes(c.encode_utf8(&mut [0; 4])) {
            if v.tokens.len() < 256 && !v.tokens.contains(&t.to_string()) {
                v.push(t, 1, 0.0);
            }
        }
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    for piece in PreTok::Qwen.split(corpus).unwrap() {
        *counts.entry(piece).or_default() += 1;
    }
    let mut words: Vec<(Vec<u32>, usize)> = counts
        .into_iter()
        .map(|(w, n)| {
            let id = |c: char| v.tokens.iter().position(|t| *t == c.to_string()).unwrap() as u32;
            (byte_level::encode_bytes(&w).map(id).collect(), n)
        })
        .collect();
    for _ in 0..MERGES {
        let mut pairs: HashMap<(u32, u32), usize> = HashMap::new();
        for (word, n) in &words {
            word.windows(2).for_each(|p| *pairs.entry((p[0], p[1])).or_default() += n);
        }
        let Some((&(a, b), _)) = pairs.iter().max_by_key(|(p, n)| (**n, std::cmp::Reverse(**p))) else { break };
        let id = v.tokens.len() as u32;
        v.merges.push(format!("{} {}", v.tokens[a as usize], v.tokens[b as usize]));
        v.push(format!("{}{}", v.tokens[a as usize], v.tokens[b as usize]), 1, 0.0);
        for (word, _) in &mut words {
            let mut i = 0;
            while i + 1 < word.len() {
                if (word[i], word[i + 1]) == (a, b) {
                    word[i] = id;
                    word.remove(i + 1);
                }
                i += 1;
            }
        }
    }
    for s in ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>", "<think>"] {
        v.push(s, 3, 0.0);
    }
    (0..20).for_each(|i| v.push(format!("<|extra_{i}|>"), 3, 0.0));
    v
}

/// Microseconds per call of `f`, repeated `times`.
fn micros(times: usize, mut f: impl FnMut() -> Vec<u32>) -> f64 {
    let start = Instant::now();
    for _ in 0..times {
        black_box(f());
    }
    start.elapsed().as_secs_f64() * 1e6 / times as f64
}

fn summary(mut us: Vec<f64>) -> String {
    us.sort_by(f64::total_cmp);
    let median = (us[(us.len() - 1) / 2] + us[us.len() / 2]) / 2.0;
    format!("median {median:.1} us (min {:.1}, max {:.1})", us[0], us[us.len() - 1])
}

fn report(tok: &Tokenizer, reference: &Reference, name: &str, text: &str, times: usize) {
    let ids = tok.encode(text, false).unwrap();
    assert_eq!(ids, reference.encode(text).unwrap(), "{name}");
    let (mut before, mut after) = (Vec::new(), Vec::new());
    for _ in 0..PAIRS {
        before.push(micros(times, || reference.encode(black_box(text)).unwrap()));
        after.push(micros(times, || tok.encode(black_box(text), false).unwrap()));
    }
    eprintln!("{name} ({} bytes, {} ids)\n  before {}\n  after  {}", text.len(), ids.len(), summary(before), summary(after));
}

#[test]
#[ignore = "timing report"]
fn encode_before_and_after() {
    let vocab = train(&(source(200_000) + &unspaced(30_000)));
    let tok = vocab.tokenizer();
    let reference = Reference::new(&tok, &vocab);
    report(&tok, &reference, "chat message", CHAT, 500);
    report(&tok, &reference, "source", &source(100_000), 1);
    report(&tok, &reference, "unspaced", &unspaced(10_000), 1);
}

/// "After" alone: the quadratic reference takes 100 times its 10 KB time here.
#[test]
#[ignore = "timing report"]
fn encode_a_long_unspaced_run() {
    let tok = train(&unspaced(30_000)).tokenizer();
    let text = unspaced(100_000);
    let ids = tok.encode(&text, false).unwrap();
    assert_eq!(tok.decode(&ids).unwrap(), text);
    let us = (0..PAIRS).map(|_| micros(1, || tok.encode(black_box(&text), false).unwrap())).collect();
    eprintln!("unspaced ({} bytes, {} ids)\n  after  {}", text.len(), ids.len(), summary(us));
}

#[test]
#[ignore = "timing report"]
fn pre_tokenizer_split_scales_linearly() {
    let texts = [("letters", "a"), ("spaces", " "), ("newlines", "\n"), ("space-newline", "  \n"), ("space-letter", "   a"), ("digits", "7"), ("CJK", "東")];
    for pre in [PreTok::Default, PreTok::Gpt2, PreTok::Smollm, PreTok::Llama3, PreTok::Qwen] {
        for (name, unit) in texts {
            let us = [10_000, 100_000].map(|n| {
                let text = unit.repeat(n / unit.len()) + "x";
                let start = Instant::now();
                let result = pre.split(&text).map(|p| p.len()).map_err(|e| e.to_string());
                (start.elapsed().as_micros(), result)
            });
            eprintln!("{pre:?} {name}: {us:?}");
        }
    }
}
