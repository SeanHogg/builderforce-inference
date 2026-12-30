//! The watch parses rarely and still reports a tool call at the token, and with the
//! calls, that parsing the whole reply after every token does.

use super::*;
use crate::openai::stream_text::StreamText;
use crate::test_work::{byte_tokenizer, count, cut, time_pairs, Gen, Work};
use crate::tokenize::Tokenizer;

/// Every format the parser accepts, whole and in parts, and what nearly is one.
const FRAGMENTS: &[&str] = &[
    "{\"name\":\"f\"}", "{\"name\":\"f\",\"arguments\":{\"a\":[1,{\"b\":2}]}}", "{\"function\":{\"name\":\"g\",\"arguments\":\"{}\"}}",
    "{\"tool_calls\":[{\"name\":\"f\"}]}", "{\"tool_calls\":[]}", "{\"x\":1}", "{\"name\":\"\"}", "{\"name\":7}", "{}", "[]", "{", "}", "[", "]",
    "[[", "]]", "[{\"x\":1},", "[{\"x\":1}, {\"name\":\"f\"}]", "[[{\"name\":\"f\"}]]", "[{\"tool_calls\":[{\"name\":\"f\"}]}]", "[1]", "[\"{\"]",
    "\"name\"", "\"name\":\"f\"", ":", ",", "\"", "\\", "\\\"", "\\\\", "<tool_call>", "</tool_call>", "<tool_", "call>", "</tool", "_call>", "<", ">",
    "<tool_call>{\"name\":\"f\"}</tool_call>", "<tool_call>\n{\"x\":1}\n</tool_call>", "<tool_call>nope</tool_call>", "```", "`", "``", "```json", "json",
    "```json\n", "```\n", "\n```", " ", "\n", "\t", "\u{3000}", "\u{a0}", "\u{2028}", "x", "Sure: ", "caf\u{e9}", "\u{1F600}", "1", "null", "true",
];

type Found = Option<(usize, Vec<ParsedToolCall>)>;

/// What stopped a reply before the watch: decode and parse everything after every token.
fn parse_every_token(tok: &Tokenizer, n: usize) -> Found {
    let ids: Vec<u32> = (0..n as u32).collect();
    let tools = offered();
    (0..n).find_map(|i| {
        let text = tok.decode(&ids[..=i]).unwrap();
        crate::test_work::add(Work::Scanned, text.len());
        parse_tool_calls(&text, &tools).map(|calls| (i, calls))
    })
}

/// The request has the tools the fragments name.
fn offered() -> OfferedTools {
    OfferedTools::named(&["f", "g", "nope"].map(String::from))
}

fn watch_every_token(tok: &Tokenizer, n: usize) -> Found {
    let (mut text, mut watch) = (StreamText::default(), ToolCallWatch::default());
    let tools = offered();
    (0..n).find_map(|i| {
        let from = text.push(tok, i as u32);
        watch.poll(&text, from, &tools).map(|calls| (i, calls))
    })
}

fn assert_same(tokens: &[Vec<u8>]) -> Found {
    let tok = byte_tokenizer(tokens);
    let want = parse_every_token(&tok, tokens.len());
    let shown: Vec<_> = tokens.iter().map(|t| String::from_utf8_lossy(t)).collect();
    assert_eq!(watch_every_token(&tok, tokens.len()), want, "{shown:?}");
    want
}

#[test]
fn regression_a_call_is_found_at_the_same_token_as_by_parsing_every_token() {
    let mut g = Gen::new(0x7001);
    let (mut calls, mut none) = (0, 0);
    for round in 0..10_000 {
        let parts = g.below(7) + 1;
        let text: String = (0..parts).map(|_| *g.pick(FRAGMENTS)).collect();
        let mut bytes = text.into_bytes();
        if round % 10 == 0 {
            let at = g.below(bytes.len());
            bytes[at] = 0xE3; // invalid or incomplete UTF-8
        }
        let longest = *g.pick(&[1, 3, 8, 40]);
        match assert_same(&cut(&mut g, &bytes, longest)) {
            Some(_) => calls += 1,
            None => none += 1,
        }
    }
    assert!(calls > 1_000 && none > 1_000, "both outcomes covered: {calls} / {none}");
}

/// Replies completed by a token with none of `}` `]` `>` or a backtick in it.
#[test]
fn regression_a_call_can_be_completed_by_a_token_without_a_closing_character() {
    let tokens = |parts: &[&[u8]]| parts.iter().map(|p| p.to_vec()).collect::<Vec<_>>();
    // An ideographic space, split: until it is whole its U+FFFD spoils the array.
    let found_at_the_last_token = |t: &[Vec<u8>]| {
        let last = t.last().unwrap();
        assert!(!last.iter().any(|b| b"}]>`".contains(b)), "no closing character in the last token");
        assert_eq!(assert_same(t).unwrap().0, t.len() - 1);
    };
    let split = tokens(&[b"[{\"x\":1},{\"name\":\"f\"}", b"]\xE3", b"\x80\x80"]);
    found_at_the_last_token(&split);
    // Whole, it is JSON but no call; with text after it, its first object is taken.
    let nested = tokens(&[b"[[{\"name\":\"f\"}]]", b" ", b"x"]);
    found_at_the_last_token(&nested);
    let fenced = tokens(&[b"```json\n[{\"tool_calls\":[{\"name\":\"f\"}]}]\n```", b"\n", b"Done"]);
    found_at_the_last_token(&fenced);
}

/// `n` tokens of a reply that is not a call: prose, or code full of closing characters.
fn reply(n: usize, code: bool) -> Vec<Vec<u8>> {
    let words: &[&str] = if code { &["if (a[i] > b) ", "{ x(); }", " // `y`\n"] } else { &["the ", "quick ", "caf\u{e9} "] };
    (0..n).map(|i| words[i % words.len()].as_bytes().to_vec()).collect()
}

#[test]
fn a_reply_token_is_scanned_once_whatever_the_reply_length() {
    for code in [false, true] {
        for n in [100, 1_000, 10_000] {
            let tokens = reply(n, code);
            let tok = byte_tokenizer(&tokens);
            let bytes: usize = tokens.iter().map(Vec::len).sum();
            let (found, after) = count(Work::Scanned, || watch_every_token(&tok, n));
            assert_eq!(found, None);
            // The reference parses all it has at every token; at 10,000 that is summed, not run.
            let before: usize = tokens.iter().scan(0, |len, t| { *len += t.len(); Some(*len) }).sum();
            println!("COUNT D1+D2 bytes scanned per reply, code={code}, {n} tokens: before {before} after {after}");
            // The first object, its one parse, and a closing tag that may start in earlier tokens.
            assert!(after as usize <= 3 * bytes + 11 * n, "{after} bytes read of {bytes}");
        }
    }
}

#[test]
#[ignore = "prints a timing table"]
fn timing_tool_watch() {
    for n in [100, 1_000] {
        let tok = byte_tokenizer(&reply(n, true));
        time_pairs(
            &format!("D1+D2 whole reply of {n} code tokens"),
            || assert!(parse_every_token(&tok, n).is_none()),
            || assert!(watch_every_token(&tok, n).is_none()),
        );
    }
}
