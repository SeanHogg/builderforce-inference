//! The streamable length is the one a search of the whole reply gives.

use super::*;
use crate::test_work::{byte_tokenizer, count, cut, time_pairs, Gen, Work};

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
