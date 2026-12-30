//! The linear-time splitter against llama.cpp's own regexes, lookahead included, on a
//! backtracking engine; and the long runs that engine cannot split.

use super::differential_tests::below;
use super::pretok::PreTok;
use super::reference::Vocab;
use crate::sample::Rng;
use fancy_regex::Regex;

const EVERY: [PreTok; 5] = [PreTok::Default, PreTok::Gpt2, PreTok::Smollm, PreTok::Llama3, PreTok::Qwen];

/// Every kind of whitespace, letters that are or fold to a contraction's, digits, the
/// punctuation the regexes name, and characters of no class they name.
pub(super) const CHARS: [char; 38] = [
    ' ', '\t', '\n', '\r', '\u{B}', '\u{C}', '\u{85}', '\u{A0}', '\u{2028}', '\u{3000}', 'a', 's', 'S', 'ſ', 'L', 'l', 'r', 'e', 'é',
    '東', '1', '2', '٣', '½', '\'', '!', '$', '+', '<', '=', '^', '~', '|', '`', '\0', '\u{301}', '\u{200B}', '👩',
];

/// `pre`'s regexes as llama.cpp spells them: a whitespace run stops before its last
/// character when text follows.
pub(super) fn llama_cpp_regexes(pre: PreTok) -> Vec<Regex> {
    let lookahead = |expr: &str| match expr.strip_suffix(r"|\s+") {
        Some(rest) if pre.keeps_line_ends() => format!(r"{rest}|\s+(?!\S)|\s+"),
        Some(rest) => format!(r"{rest}|\s+(?!\S)"),
        None => expr.to_string(),
    };
    pre.exprs().iter().map(|e| Regex::new(&lookahead(e)).unwrap()).collect()
}

/// `text` split by `regexes` in sequence, keeping the text between matches.
pub(super) fn backtracking_split(regexes: &[Regex], text: &str) -> Vec<String> {
    let mut pieces = vec![text.to_string()];
    for re in regexes {
        let mut next = Vec::new();
        for piece in &pieces {
            let mut last = 0;
            for m in re.find_iter(piece).map(Result::unwrap) {
                next.extend([&piece[last..m.start()], m.as_str()].map(String::from));
                last = m.end();
            }
            next.push(piece[last..].to_string());
        }
        next.retain(|p| !p.is_empty());
        pieces = next;
    }
    pieces.retain(|p| !p.is_empty());
    pieces
}

#[test]
fn every_chain_splits_like_llama_cpps_regexes() {
    let mut rng = Rng(5);
    let chains = EVERY.map(|pre| (pre, llama_cpp_regexes(pre)));
    for _ in 0..3_000 {
        // A few characters near each other in the table: long runs of one class.
        let (from, kinds) = (below(&mut rng, CHARS.len()), 1 + below(&mut rng, CHARS.len()));
        let len = below(&mut rng, 40);
        let text: String = (0..len).map(|_| CHARS[(from + below(&mut rng, kinds)) % CHARS.len()]).collect();
        for (pre, regexes) in &chains {
            assert_eq!(pre.split(&text).unwrap(), backtracking_split(regexes, &text), "{pre:?} {text:?}");
        }
    }
}

#[test]
fn regression_a_run_of_a_million_characters_is_split() {
    // regression: the backtracking engine gave up ("Max stack size exceeded for
    // backtracking") on a run of about a million characters of one class.
    const N: usize = 1_200_000;
    let text = "a".repeat(N) + &" ".repeat(N) + "x";
    // The three regexes with a whitespace run; `Default` and `Smollm` run GPT-2's.
    for pre in [PreTok::Gpt2, PreTok::Llama3, PreTok::Qwen] {
        let lengths: Vec<usize> = pre.pieces(&text).into_iter().map(str::len).collect();
        assert_eq!(lengths, [N, N - 1, 2], "{pre:?}");
    }
}

#[test]
fn regression_a_prompt_with_a_million_character_run_is_encoded() {
    const N: usize = 1_200_000;
    let mut vocab = Vocab { pre: "qwen2", merges: vec!["a a".into()], ..Vocab::default() };
    ["a", "aa"].iter().for_each(|t| vocab.push(*t, 1, 0.0));
    let ids = vocab.tokenizer().encode(&"a".repeat(N), false).unwrap();
    assert_eq!((ids.len(), ids.iter().all(|&id| id == 1)), (N / 2, true));
}
