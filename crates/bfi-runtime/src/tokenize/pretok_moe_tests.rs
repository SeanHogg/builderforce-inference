//! The pre-tokenizers of DeepSeek V2 and V3 and of GLM. The expected pieces were made with
//! Python's `regex` module from llama.cpp's own patterns (`src/llama-vocab.cpp` of b13628,
//! lookaheads included), applied one after the other.

use super::pretok::PreTok;
use super::pretok_linear_tests::{backtracking_split, llama_cpp_regexes, CHARS};
use super::reference::Vocab;
use super::differential_tests::below;
use crate::sample::Rng;

const NEW: [PreTok; 3] = [PreTok::DeepseekLlm, PreTok::DeepseekV3, PreTok::Glm4];

/// A text, and its pieces for each of [`NEW`].
type Case = (&'static str, [&'static [&'static str]; 3]);

const CASES: [Case; 4] = [
    // Contractions, digits, line ends, double and trailing spaces.
    (
        "I'm HE'S 12345 don't\r\n\r\nstop  now  ",
        [
            &[
                "I", "'", "m", " HE", "'", "S", " ", "1", "2", "3", "4", "5", " don", "'", "t", "\r", "\n", "\r", "\n", "stop", " ",
                " now", "  ",
            ],
            &["I", "'m", " HE", "'S", " ", "123", "45", " don", "'t", "\r\n\r\n", "stop", " ", " now", "  "],
            &["I", "'m", " HE", "'S", " ", "123", "45", " don", "'t", "\r\n\r\n", "stop", " ", " now", "  "],
        ],
    ),
    // Accents, Japanese, Chinese, Korean, an emoji. DeepSeek V2 splits "naïve" at the accent.
    (
        "na\u{EF}ve caf\u{E9} \u{6771}\u{4EAC}\u{306F}2024\u{5E74}\u{3001}\u{D55C}\u{AD6D}\u{C5B4} \u{1F600}!! x=1.5e10;\n\tdone\n",
        [
            &[
                "na", "\u{EF}", "ve", " caf", "\u{E9}", " ", "\u{6771}\u{4EAC}\u{306F}", "2", "0", "2", "4", "\u{5E74}", "\u{3001}",
                "\u{D55C}\u{AD6D}\u{C5B4}", " \u{1F600}", "!!", " x", "=", "1", ".", "5", "e", "1", "0", ";", "\n", "\tdone", "\n",
            ],
            &[
                "na\u{EF}ve", " caf\u{E9}", " ", "\u{6771}\u{4EAC}\u{306F}", "202", "4", "\u{5E74}", "\u{3001}",
                "\u{D55C}\u{AD6D}\u{C5B4}", " \u{1F600}!!", " x", "=", "1", ".", "5", "e", "10", ";\n", "\tdone", "\n",
            ],
            &[
                "na\u{EF}ve", " caf\u{E9}", " \u{6771}\u{4EAC}\u{306F}", "202", "4", "\u{5E74}", "\u{3001}\u{D55C}\u{AD6D}\u{C5B4}",
                " \u{1F600}!!", " x", "=", "1", ".", "5", "e", "10", ";\n", "\tdone", "\n",
            ],
        ],
    ),
    // A combining accent, ideographic spaces, runs of punctuation, spaces before a line end.
    (
        "e\u{301}t 'tis\u{3000}\u{3000}$5.00 <b>\u{201C}ok\u{201D}</b>\u{2026}  \n  end",
        [
            &[
                "e", "\u{301}", "t", " '", "tis", "\u{3000}\u{3000}", "$", "5", ".", "0", "0", " <", "b", ">", "\u{201C}", "ok",
                "\u{201D}", "</", "b", ">", "\u{2026}", "  ", "\n", " ", " end",
            ],
            &[
                "e\u{301}t", " '", "tis", "\u{3000}", "\u{3000}", "$", "5", ".", "00", " <", "b", ">\u{201C}", "ok", "\u{201D}</",
                "b", ">\u{2026}", "  \n", " ", " end",
            ],
            &[
                "e", "\u{301}t", " '", "tis", "\u{3000}", "\u{3000}", "$", "5", ".", "00", " <", "b", ">\u{201C}", "ok",
                "\u{201D}</", "b", ">\u{2026}", "  \n", " ", " end",
            ],
        ],
    ),
    // Punctuation before a word, Cyrillic, digits that are not 0 to 9, trailing tabs.
    (
        "(self._x) \u{43F}\u{440}\u{438}\u{432}\u{435}\u{442} \u{BD}\u{663} `a`\t\t",
        [
            &[
                "(", "self", "._", "x", ")", " \u{43F}\u{440}\u{438}\u{432}\u{435}\u{442}", " ", "\u{BD}", "\u{663}", " `", "a", "`",
                "\t\t",
            ],
            &["(self", "._", "x", ")", " \u{43F}\u{440}\u{438}\u{432}\u{435}\u{442}", " ", "\u{BD}\u{663}", " `", "a", "`", "\t\t"],
            &["(self", "._", "x", ")", " \u{43F}\u{440}\u{438}\u{432}\u{435}\u{442}", " ", "\u{BD}\u{663}", " `", "a", "`", "\t\t"],
        ],
    ),
];

#[test]
fn deepseek_and_glm_split_as_their_regexes_do() {
    for (text, expected) in CASES {
        for (pre, pieces) in NEW.into_iter().zip(expected) {
            assert_eq!(pre.pieces(text), pieces, "{pre:?} {text:?}");
        }
    }
    assert!(NEW.iter().all(|pre| pre.pieces("").is_empty()));
}

#[test]
fn random_texts_split_like_a_backtracking_engine_splits_them() {
    let mut rng = Rng(11);
    let chains = NEW.map(|pre| (pre, llama_cpp_regexes(pre)));
    for _ in 0..3_000 {
        let (from, kinds) = (below(&mut rng, CHARS.len()), 1 + below(&mut rng, CHARS.len()));
        let len = below(&mut rng, 40);
        let text: String = (0..len).map(|_| CHARS[(from + below(&mut rng, kinds)) % CHARS.len()]).collect();
        for (pre, regexes) in &chains {
            assert_eq!(pre.split(&text).unwrap(), backtracking_split(regexes, &text), "{pre:?} {text:?}");
        }
    }
}

/// A splitter that read a run again for each of its characters would not end in the test's time.
#[test]
fn runs_of_a_million_characters_are_split_in_linear_time() {
    const N: usize = 1_200_000;
    let text = "a".repeat(N) + &" ".repeat(N) + "x";
    for pre in NEW {
        let lengths: Vec<usize> = pre.pieces(&text).into_iter().map(str::len).collect();
        assert_eq!(lengths, [N, N - 1, 2], "{pre:?}");
        for unit in ["!", "\n", "7", "\u{6771}", " \n", "\u{301}", " \u{1F600}", "\u{3000}"] {
            let text = unit.repeat(N / 12) + "x";
            assert_eq!(pre.pieces(&text).concat(), text, "{pre:?} {unit:?}");
        }
    }
}

#[test]
fn regression_moe_names_are_not_unknown_ones() {
    // regression: each of these fell back to GPT-2's regex, and gave the model other tokens.
    for (name, pre) in [
        ("deepseek-llm", PreTok::DeepseekLlm),
        ("deepseek-v3", PreTok::DeepseekV3),
        ("glm4", PreTok::Glm4),
        ("glm5", PreTok::Glm4),
        // What the distills of R1 and the Qwen3 MoE models name.
        ("deepseek-r1-qwen", PreTok::Qwen),
        ("llama-bpe", PreTok::Llama3),
        ("qwen2", PreTok::Qwen),
    ] {
        assert_eq!(PreTok::from_name(name), pre, "{name}");
    }
    // Only GLM's takes a whole vocabulary entry before the merges; none adds a BOS unasked.
    assert_eq!(NEW.map(PreTok::ignore_merges), [false, false, true]);
    assert_eq!(NEW.map(PreTok::default_add_bos), [false; 3]);
}

#[test]
fn a_vocabulary_word_is_one_token_for_glm_and_merges_for_deepseek() {
    let ids = |pre| {
        let mut vocab = Vocab { model: Some("gpt2"), pre, merges: vec!["h e".into(), "l l".into()], ..Vocab::default() };
        ["h", "e", "l", "o", "\u{120}", "he", "ll", "\u{120}hello", "hello"].iter().for_each(|t| vocab.push(*t, 1, 0.0));
        vocab.tokenizer().encode("hello hello", true).unwrap()
    };
    assert_eq!(ids("glm4"), [8, 7]);
    for pre in ["deepseek-llm", "deepseek-v3"] {
        assert_eq!(ids(pre), [5, 6, 3, 4, 5, 6, 3], "{pre}");
    }
}

#[test]
fn regression_a_long_s_ends_a_contraction() {
    // regression: Llama 3's regex listed the two cases of each letter, and U+017F folds to s.
    for pre in [PreTok::Llama3, PreTok::Glm4, PreTok::Qwen] {
        assert_eq!(pre.pieces("he'\u{17F}a"), ["he", "'\u{17F}", "a"], "{pre:?}");
    }
}
