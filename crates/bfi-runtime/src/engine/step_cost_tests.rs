//! What one native decode step does for a constrained reply or one with tools.

use super::decode_tests::{engine, greedy, run, PROMPT};
use super::tool_stop::ToolStop;
use super::*;
use crate::test_work::{byte_tokenizer, count, cut, Gen, Work};
use crate::tools::{parse_tool_calls, OfferedTools, ToolChoice};

fn with_tools() -> SampleParams {
    SampleParams { tool_choice: ToolChoice::Auto, tool_names: vec!["f".into()], ..greedy(8) }
}

/// The tool stop as it was: decode and parse the whole reply.
fn whole_reply_is_a_call(tok: &Tokenizer, generated: &[u32]) -> bool {
    parse_tool_calls(&tok.decode(generated).unwrap_or_default(), &OfferedTools::named(&["f".into()])).is_some()
}

#[test]
fn regression_a_generation_stops_at_the_same_token_even_after_an_undecodable_id() {
    let mut g = Gen::new(0xD1);
    let texts = ["Sure: {\"name\":\"f\",\"arguments\":{\"q\":\"\u{e9}\"}} ok", "<tool_call>{\"name\":\"f\"}</tool_call>", "[{\"x\":1},{\"name\":\"f\"}]\u{3000}"];
    let mut stops = 0;
    for _ in 0..600 {
        let tokens = cut(&mut g, g_text(&texts, stops).as_bytes(), 6);
        let tok = byte_tokenizer(&tokens);
        let mut ids: Vec<u32> = (0..tokens.len() as u32).collect();
        if g.below(3) == 0 {
            ids.insert(g.below(ids.len()), 1_000_000);
        }
        let mut stop = ToolStop::new(&with_tools()).unwrap();
        for i in 0..ids.len() {
            let want = whole_reply_is_a_call(&tok, &ids[..=i]);
            assert_eq!(stop.push(&tok, ids[i]), want, "{ids:?} at {i}");
            if want {
                stops += 1;
                break;
            }
        }
    }
    assert!(stops > 200);
}

fn g_text<'a>(texts: &[&'a str], n: usize) -> &'a str {
    texts[n % texts.len()]
}

#[test]
fn regression_the_engine_ends_the_sequence_on_the_token_that_completes_the_call() {
    // The toy model cycles 1 2 3 4: token 2 completes the call.
    let vocab = ["-", "{\"name\":", "\"f\"}", ".", ".", "."].map(|s| s.as_bytes().to_vec());
    let mut e = engine(false, None);
    e.tokenizer = byte_tokenizer(&vocab);
    let mut slot = e.prefill_ids(PROMPT.to_vec(), &with_tools(), false).unwrap();
    for (tok, pushed) in [(1, Pushed::Continue), (2, Pushed::Stopped)] {
        assert_eq!(e.push_token(&mut slot, tok), pushed);
    }
    assert!(slot.done);
    let mut plain = e.prefill_ids(PROMPT.to_vec(), &greedy(8), false).unwrap();
    assert!(plain.tool_stop.is_none(), "no tools, nothing to watch");
    assert_eq!(e.push_token(&mut plain, 1), Pushed::Continue);
    assert_eq!(e.push_token(&mut plain, 2), Pushed::Continue);
}

#[test]
fn the_vocabulary_is_decoded_once_per_engine_not_once_per_token() {
    let json = |n| SampleParams { json_object: true, ..greedy(n) };
    for n in [10u32, 50, 100] {
        let mut e = engine(false, None);
        // An object this vocabulary can open and not close.
        e.tokenizer = byte_tokenizer(&["{", "b", "c", "d", "e", "f"].map(|s| s.as_bytes().to_vec()));
        let (out, decoded) = count(Work::Decoded, || run(&mut e, &PROMPT, &json(n)));
        assert_eq!(out.len(), n as usize);
        println!("COUNT M3 pieces decoded, V=6, {n} tokens: before {} after {decoded}", (0..n).map(|h| h + 6).sum::<u32>());
        assert_eq!(decoded, 6);
        let (_, again) = count(Work::Decoded, || run(&mut e, &PROMPT, &json(n)));
        assert_eq!(again, 0, "the next request reuses them");
    }
}
