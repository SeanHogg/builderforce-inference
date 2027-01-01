//! The constraint mask reads the reply once and each piece once, and masks exactly what
//! rescanning the reply for every piece masked.

use super::*;
use crate::test_work::{count, time_pairs, Gen, Work};
use crate::tokenize::Tokenizer;

#[path = "constraint_reference.rs"]
mod reference;

/// Fragments that move every state of the scan, and split its keys, strings and escapes.
const FRAGMENTS: &[&str] = &[
    "", " ", "\n", "\t ", "{", "}", "[", "]", "\"", "\\", ":", ",", "{\"", "\"}", "}}", "}]", "{}", "[]", "\\\"", "\\\\", "\\u00",
    "\"name\"", "\"name\":", "\"name\" :", "\"name\": \"", "\"na", "me\"", "name", "\"name", "n", "ame\"", "\"\"name\"", "\"name\"name\"",
    "lookup", "look", "up", "lo", "other", "lookup\"", "lookup\",", "\"lookup\"", "l\\\"q", "caf\u{e9}", "\u{e9}", "caf", "\u{FFFD}",
    "{\"name\":\"lookup\"", "{\"name\":\"lookup\",\"arguments\":{", "{\"x\":\"\\\"name\\\":1\",", "{\"a\":{\"name\"", "\"arguments\":", "1", "null",
    "\"name\":1", "x", "a", "ab", "b", "abc", "\u{3000}", "} ", "} x", "{ \"name\"\n:\n\"", "}\n",
];

const TOOL_NAMES: &[&str] = &["lookup", "look", "lookup2", "caf\u{e9}", "l\\\"q", "other", ""];

fn pieces() -> Vec<String> {
    FRAGMENTS.iter().map(|s| s.to_string()).collect()
}

fn random_params(g: &mut Gen) -> SampleParams {
    let names = (0..g.below(4)).map(|_| g.pick(TOOL_NAMES).to_string()).collect();
    let grammars = [
        None,
        None,
        Some("root ::= \"abcab\""),
        Some("root ::= \"caf\u{e9} {}\""),
        Some("root ::= \"\""),
        Some("root ::= id(3) | id(9)"),
        Some("root ::= [a-z]+"),
        Some("nonsense"),
    ];
    SampleParams {
        json_object: g.below(2) == 0,
        tool_choice: match g.below(4) {
            0 => ToolChoice::None,
            1 => ToolChoice::Auto,
            2 => ToolChoice::Required,
            _ => ToolChoice::Named(g.pick(TOOL_NAMES).to_string()),
        },
        tool_names: names,
        grammar: g.pick(&grammars).map(String::from),
        ..SampleParams::default()
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn regression_the_mask_is_the_one_a_full_rescan_gives() {
    let pieces = pieces();
    let v = pieces.len() + 2; // two ids past the vocabulary
    let decode = |id: u32| pieces.get(id as usize).cloned().unwrap_or_default();
    let mut g = Gen::new(0xC0_57);
    let (mut allowed, mut refused) = (0, 0);
    for _ in 0..1500 {
        let p = random_params(&mut g);
        // Mostly follow the constraint, so the scan gets deep; sometimes stray from it.
        let stray = g.below(4) == 0;
        let mut generated: Vec<u32> = Vec::new();
        for _ in 0..g.below(24) + 1 {
            let logits: Vec<f32> = (0..v).map(|_| g.unit() * 8.0 - 4.0).collect();
            let mut want = logits.clone();
            reference::apply_constraint(&mut want, &generated, &p, decode);
            let mut owned = logits.clone();
            apply_constraint(&mut owned, &generated, &p, decode);
            assert_eq!(bits(&owned), bits(&want), "{p:?} after {generated:?}");
            let lent = masked(&logits, &generated, &p, || &pieces);
            assert_eq!(bits(&lent), bits(&want), "{p:?} after {generated:?}");

            let open: Vec<u32> = (0..v as u32).filter(|&i| want[i as usize].is_finite()).collect();
            allowed += open.len();
            refused += v - open.len();
            generated.push(if open.is_empty() || stray && g.below(5) == 0 { g.below(v) as u32 } else { *g.pick(&open) });
        }
    }
    assert!(allowed > 10_000 && refused > 10_000, "both outcomes covered: {allowed} / {refused}");
}

/// Every way to cut a text in two gives the state of the whole.
#[test]
fn a_name_is_found_across_every_piece_boundary() {
    let p = SampleParams {
        tool_choice: ToolChoice::Named("lo\\\"k".into()),
        tool_names: vec!["lo\\\"k".into()],
        ..SampleParams::default()
    };
    for text in [
        r#"{"name" : "lo\"k"}"#,
        r#"{"name" : "lo\"x"}"#,
        r#"{"x":"\"name\"","name"name":"lo\"k"}"#,
        r#"{"name" "name":"lo"#,
        r#"{"name":7}"#,
    ] {
        for cut in 0..=text.len() {
            let (a, b) = text.split_at(cut);
            let decode = |id: u32| if id == 0 { a.to_string() } else { b.to_string() };
            let (mut want, mut got) = ([1.0; 2], [1.0; 2]);
            reference::apply_constraint(&mut want, &[0], &p, decode);
            apply_constraint(&mut got, &[0], &p, decode);
            assert_eq!(got, want, "{text} cut at {cut}");
        }
    }
}

/// A `{"text":"…` reply of `n` tokens, over the fragments.
fn long_reply(n: usize) -> Vec<u32> {
    let id = |s: &str| FRAGMENTS.iter().position(|f| *f == s).unwrap() as u32;
    let mut ids = vec![id("{\""), id("abc"), id("\""), id(":"), id("\"")];
    ids.resize(n, id("lookup"));
    ids
}

fn json_params() -> SampleParams {
    SampleParams { json_object: true, ..SampleParams::default() }
}

#[test]
fn a_masked_token_reads_the_reply_once_not_once_per_piece() {
    let pieces = pieces();
    let v = pieces.len();
    let vocab_bytes: usize = pieces.iter().map(String::len).sum();
    let logits = vec![0.0; v];
    let decode = |id: u32| pieces[id as usize].clone();
    for n in [100, 1_000, 10_000] {
        let reply = long_reply(n);
        let reply_bytes: usize = reply.iter().map(|&i| pieces[i as usize].len()).sum();
        let (_, after) = count(Work::Scanned, || masked(&logits, &reply, &json_params(), || &pieces));
        let (_, before) = count(Work::Scanned, || {
            reference::apply_constraint(&mut logits.clone(), &reply, &json_params(), decode)
        });
        println!("COUNT M1 bytes scanned per token, V={v}, reply {n} tokens: before {before} after {after}");
        assert_eq!(after as usize, reply_bytes + vocab_bytes);
        assert_eq!(before as usize, v * reply_bytes + vocab_bytes);
    }
}

#[test]
fn an_unconstrained_reply_is_never_copied_and_an_id_grammar_never_needs_pieces() {
    let logits = [1.0, 2.0];
    let plain = masked(&logits, &[], &SampleParams::default(), || unreachable!("no constraint, no pieces"));
    assert_eq!(plain.as_ptr(), logits.as_ptr());
    let ids = SampleParams { grammar: Some("root ::= id(0)".into()), ..SampleParams::default() };
    let only = masked(&logits, &[], &ids, || unreachable!("ids need no text"));
    assert_eq!(*only, [1.0, f32::NEG_INFINITY]);
}

#[test]
fn grammar_supported_is_exactly_the_enforced_subset() {
    for g in [
        "root ::= id(1)",
        "root ::= id(1) | id(2) | id(42)",
        "  root ::= id(3) | id(9)  ",
        "root ::= \"hello\"",
        "root ::= \"{}\"",
        "root ::= \"\"",
        "root ::= \"hello\"  ",
    ] {
        assert!(grammar_supported(g), "{g:?}");
    }
    for g in [
        "",
        "   ",
        "root ::= object",
        "root ::= [a-z]+",
        "nonsense",
        "root ::= id()",
        "root ::= id(\"1\")",
        "root := \"missing one colon\"",
        "root ::= \"yes\" | \"no\"",
        "root ::= \"yes\" junk",
    ] {
        assert!(!grammar_supported(g), "{g:?}");
    }
}

#[test]
fn regression_a_literal_with_an_alternative_or_trailing_junk_is_not_enforced_as_its_first_literal() {
    // regression: `root ::= "yes" | "no"` (and trailing junk after the closing quote)
    // parsed as the literal "yes" alone, so "no" was masked out instead of allowed.
    for g in ["root ::= \"yes\" | \"no\"", "root ::= \"yes\" junk"] {
        let p = SampleParams { grammar: Some(g.into()), ..SampleParams::default() };
        assert!(ReplyPrefix::new(&p).is_none(), "{g:?} leaves the text unconstrained");
        assert!(!grammar_supported(g), "{g:?}");
    }
    // The single literal stays enforced, with whitespace after the closing quote allowed.
    for g in ["root ::= \"yes\"", "root ::= \"yes\"  ", "root ::= \"\""] {
        let p = SampleParams { grammar: Some(g.into()), ..SampleParams::default() };
        assert!(ReplyPrefix::new(&p).is_some(), "{g:?}");
        assert!(grammar_supported(g), "{g:?}");
    }
}

#[test]
fn regression_literal_escapes_decode_to_their_bytes() {
    // regression: hand slicing enforced the raw text, so `\n` was backslash + 'n' and
    // `\"` ended the literal early. The literal is the JSON string it is written as.
    let lit = |g: &str| constraint::parse_literal_root(g);
    assert_eq!(lit(r#"root ::= "yes\n""#).as_deref(), Some("yes\n"));
    assert_eq!(lit(r#"root ::= "a\"b""#).as_deref(), Some("a\"b"));
    assert_eq!(lit(r#"root ::= "a\\b""#).as_deref(), Some("a\\b"));
    assert_eq!(lit(r#"root ::= "\t\r\n""#).as_deref(), Some("\t\r\n"));
    assert_eq!(lit("root ::= \"caf\\u00e9\"").as_deref(), Some("caf\u{e9}"));
    assert_eq!(lit(r#"root ::= "café""#).as_deref(), Some("café"));
    assert_eq!(lit(r#"root ::= "yes"  "#).as_deref(), Some("yes"), "trailing whitespace still allowed");
    assert_eq!(lit(r#"root ::= """#).as_deref(), Some(""));
    for g in [r#"root ::= "yes" | "no""#, r#"root ::= "yes" junk"#, r#"root ::= "yes"#, r#"root ::= "a\x""#] {
        assert_eq!(lit(g), None, "{g:?}");
    }
}

#[test]
fn regression_an_escaped_literal_is_enforced_as_the_decoded_bytes() {
    // `root ::= "yes\n"` requires a real newline, never backslash + 'n'.
    let p = SampleParams { grammar: Some(r#"root ::= "yes\n""#.into()), ..SampleParams::default() };
    let mut so_far = ReplyPrefix::new(&p).expect("the literal constrains");
    for piece in ["y", "e", "s"] {
        assert!(so_far.allows(piece), "{piece:?}");
        so_far.push(piece);
    }
    assert!(so_far.allows("\n"), "the decoded newline");
    assert!(!so_far.allows("\\"), "never the raw backslash");
    so_far.push("\n");
    assert!(so_far.complete());
}

#[test]
fn token_pieces_is_decode_of_each_id() {
    let tok = Tokenizer::from_parts(vec!["a".into(), "<0xC3>".into(), "\u{e9}".into()], vec![]);
    let pieces = token_pieces(&tok);
    assert_eq!(pieces, ["a", "\u{FFFD}", "\u{e9}"]);
    assert_eq!(pieces.len(), tok.n_vocab());
}

/// `cargo test --release -p bfi-runtime timing -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "prints a timing table"]
fn timing_constraint() {
    let pieces: Vec<String> = (0..20_000).map(|i| FRAGMENTS[i % FRAGMENTS.len()].to_string()).collect();
    let logits = vec![0.0; pieces.len()];
    for n in [100, 1_000] {
        let reply = long_reply(n);
        time_pairs(
            &format!("M1-M3 mask, V=20000, reply {n} tokens"),
            || {
                let mut l = logits.clone();
                reference::apply_constraint(&mut l, &reply, &json_params(), |id| pieces[id as usize].clone());
                std::hint::black_box(l);
            },
            || {
                std::hint::black_box(masked(&logits, &reply, &json_params(), || &pieces));
            },
        );
    }
}

#[test]
#[ignore = "prints a timing table"]
fn timing_unconstrained() {
    let logits = vec![0.5f32; 150_000];
    let plain = SampleParams::default();
    time_pairs(
        "M4 unconstrained logits, V=150000",
        || drop(std::hint::black_box(logits.to_vec())),
        || drop(std::hint::black_box(masked(&logits, &[], &plain, || &[]))),
    );
}
