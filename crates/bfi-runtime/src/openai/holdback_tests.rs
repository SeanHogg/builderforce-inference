//! The streamable length is the one a search of the whole reply gives.

use super::*;
use crate::test_work::{byte_tokenizer, count, cut, time_pairs, Gen, Work};
use crate::tools::TOOL_CALL_OPEN;

/// `streamable_end` as it was: every search from the reply's first byte.
fn whole_search(text: &str, stop: &[String], tools_on: bool, finished: bool) -> usize {
    let mut end = text.len();
    if tools_on {
        let t = text.trim_start();
        let lead = text.len() - t.len();
        if t.is_empty() || t.starts_with('{') || t.starts_with("```") || "```".starts_with(t) {
            return lead;
        }
        if let Some(at) = text.find("<tool_call>") {
            end = end.min(at);
        }
    }
    if finished {
        return end;
    }
    let mut markers: Vec<&str> = stop.iter().map(String::as_str).collect();
    if tools_on {
        markers.push("<tool_call>");
    }
    end -= partial_marker_suffix(&text[..end], &markers);
    while text[..end].ends_with('\u{FFFD}') {
        end -= '\u{FFFD}'.len_utf8();
    }
    end
}

const FRAGMENTS: &[&str] = &[
    "<tool_call>", "<tool_", "call>", "<", "<<tool_call>", " ", "\n", "\u{3000}", "{", "`", "```", "abc", "caf\u{e9}", "\u{1F600}", "ST", "OP", "STOP", "l>",
];

#[test]
fn regression_the_streamable_length_is_the_one_a_whole_search_gives() {
    let mut g = Gen::new(0x401D);
    for _ in 0..20_000 {
        let text: String = (0..g.below(9) + 1).map(|_| *g.pick(FRAGMENTS)).collect();
        let longest = *g.pick(&[1, 4, 16]);
        let tokens = cut(&mut g, text.as_bytes(), longest);
        let tok = byte_tokenizer(&tokens);
        let stop: Vec<String> = [vec![], vec!["STOP".to_string()], vec!["call>".into(), " ".into()]][g.below(3)].clone();
        let tools_on = g.below(4) != 0;
        let (mut reply, mut hold) = (StreamText::default(), Holdback::default());
        for i in 0..tokens.len() {
            reply.push(&tok, i as u32);
            // A stop string cuts the reply, possibly through a marker found earlier.
            let at = stop.iter().filter_map(|s| reply.as_str().find(s.as_str())).min();
            if let Some(at) = at {
                reply.truncate(at);
            }
            let want = whole_search(reply.as_str(), &stop, tools_on, at.is_some());
            let got = hold.streamable_end(&reply, &stop, tools_on, at.is_some());
            assert_eq!(got, want, "{:?} stop={stop:?} tools={tools_on}", reply.as_str());
            if at.is_some() {
                break;
            }
        }
    }
}

#[test]
fn a_token_searches_what_it_added_not_the_whole_reply() {
    for n in [100usize, 1_000, 10_000] {
        let tok = byte_tokenizer(&[b"word ".to_vec()]);
        let (mut reply, mut hold) = (StreamText::default(), Holdback::default());
        let (_, after) = count(Work::Scanned, || {
            for _ in 0..n {
                reply.push(&tok, 0);
                hold.streamable_end(&reply, &[], true, false);
            }
        });
        let before = 5 * n * (n + 1) / 2;
        println!("COUNT T2 bytes searched per reply, {n} tokens: before {before} after {after}");
        assert!(after as usize <= n * (5 + TOOL_CALL_OPEN.len()));
    }
}

/// What a client with tools on has after each token of an unfinished reply.
fn streamed(tokens: &[Vec<u8>]) -> Vec<String> {
    let tok = byte_tokenizer(tokens);
    let (mut reply, mut hold, mut sent) = (StreamText::default(), Holdback::default(), 0);
    let after = |id: usize| {
        reply.push(&tok, id as u32);
        // As a turn sends it: what is out stays out.
        sent = hold.streamable_end(&reply, &[], true, false).max(sent);
        reply.as_str()[..sent].to_string()
    };
    (0..tokens.len()).map(after).collect()
}

/// DeepSeek's tags as the tokens of its vocabulary, and the text between them in words.
const DEEPSEEK_V31: &[&str] = &[
    "<｜tool▁calls▁begin｜>", "<｜tool▁call▁begin｜>", "read", "<｜tool▁sep｜>", "{\"path\"", ": \"a.rs\"", "}", "<｜tool▁call▁end｜>", "<｜tool▁calls▁end｜>",
];
const DEEPSEEK_R1: &[&str] = &[
    "<｜tool▁calls▁begin｜>", "<｜tool▁call▁begin｜>", "function", "<｜tool▁sep｜>", "read", "\n```json\n", "{\"path\": \"a.rs\"}", "\n```", "<｜tool▁call▁end｜>",
    "<｜tool▁calls▁end｜>",
];

#[test]
fn regression_a_deepseek_call_is_never_streamed_as_text() {
    // regression: only `<tool_call>` was held back, so the client got DeepSeek's tags, and the
    // name and arguments between them, as text until the call was complete.
    let said = "I will read caf\u{e9} a<b.\n";
    let mut g = Gen::new(0x401E);
    for call in [DEEPSEEK_V31, DEEPSEEK_R1, &DEEPSEEK_V31[1..]] {
        let tokens: Vec<Vec<u8>> = ["I will", " read caf\u{e9}", " a<b.\n"].iter().chain(call).map(|t| t.as_bytes().to_vec()).collect();
        let sent = streamed(&tokens);
        // The text before the call goes out as it comes, and nothing after it.
        assert_eq!(sent[..3], ["I will", "I will read caf\u{e9}", said]);
        assert!(sent[3..].iter().all(|sent| sent == said), "{sent:?}");

        let text = format!("{said}{}", call.concat());
        for _ in 0..500 {
            let longest = *g.pick(&[1, 2, 5, 30]);
            let tokens = cut(&mut g, text.as_bytes(), longest);
            let sent = streamed(&tokens);
            assert!(sent.iter().all(|sent| said.starts_with(sent.as_str())), "{sent:?}");
            assert_eq!(sent.last().unwrap(), said);
        }
    }
}

#[test]
fn a_partial_tag_that_turns_out_to_be_text_is_released() {
    for (tokens, expected) in [
        (["a ", "<｜tool▁calls", " x"], ["a ", "a ", "a <｜tool▁calls x"]),
        (["a ", "<｜", "User｜>"], ["a ", "a ", "a <｜User｜>"]),
        (["a ", "<tool", "box>"], ["a ", "a ", "a <toolbox>"]),
        // A closing tag alone opens nothing.
        (["a ", "<｜tool▁call▁", "end｜>"], ["a ", "a ", "a <｜tool▁call▁end｜>"]),
    ] {
        assert_eq!(streamed(&tokens.map(|t| t.as_bytes().to_vec())), expected);
    }
}

#[test]
fn regression_half_a_character_does_not_release_the_tag_before_it() {
    // regression: a `<` was sent when a token ended inside the character after it.
    let tag = "<｜tool▁calls▁begin｜>".as_bytes();
    let tokens: Vec<Vec<u8>> = [&b"a "[..]].into_iter().chain(tag.chunks(1)).map(<[u8]>::to_vec).collect();
    assert!(streamed(&tokens).iter().all(|sent| sent == "a "));
    // Part of another character than the tag's lets go of it.
    let other: Vec<Vec<u8>> = [&b"a "[..], "<｜tool".as_bytes(), b"\xE3\x80", b"\x80"].map(<[u8]>::to_vec).to_vec();
    assert_eq!(streamed(&other), ["a ", "a ", "a <｜tool", "a <｜tool\u{3000}"]);
}

#[test]
fn the_first_opening_tag_ends_the_text_and_a_cut_through_it_frees_what_is_left() {
    let tokens = ["a ", "<｜tool▁call▁begin｜>", "f", "<tool_call>"].map(|t| t.as_bytes().to_vec());
    let tok = byte_tokenizer(&tokens);
    let (mut reply, mut hold) = (StreamText::default(), Holdback::default());
    for id in 0..tokens.len() {
        reply.push(&tok, id as u32);
        assert_eq!(hold.streamable_end(&reply, &[], true, false), 2);
    }
    // A stop string found inside the tag.
    reply.truncate("a <｜tool".len());
    assert_eq!(hold.streamable_end(&reply, &["▁call".to_string()], true, true), "a <｜tool".len());
}

#[test]
#[ignore = "prints a timing table"]
fn timing_holdback() {
    let tok = byte_tokenizer(&[b"word ".to_vec()]);
    for n in [1_000, 10_000] {
        let grow = |end: &mut dyn FnMut(&StreamText) -> usize| {
            let mut reply = StreamText::default();
            for _ in 0..n {
                reply.push(&tok, 0);
                std::hint::black_box(end(&reply));
            }
        };
        time_pairs(
            &format!("T2 whole reply of {n} tokens"),
            || grow(&mut |r| whole_search(r.as_str(), &[], true, false)),
            || {
                let mut hold = Holdback::default();
                grow(&mut |r| hold.streamable_end(r, &[], true, false));
            },
        );
    }
}
