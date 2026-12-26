//! Where a chat answer ends, on the SentencePiece vocabulary of each family.

use super::*;
use crate::tokenize::ends_tests::{family, FAMILIES, WORDS};

fn turn() -> ChatTurn {
    let request = r#"{"messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":32}"#;
    let plan = ChatRequest::from_json(request).unwrap().plan(None).unwrap();
    ChatTurn::new(&plan, &[0], 100, "c".into(), 0).unwrap()
}

/// Every one of [`WORDS`], whose text holds `<|end|>`, then the token a turn ends with.
#[test]
fn regression_an_answer_stops_at_its_family_s_end_of_turn_and_not_at_text_like_it() {
    for (name, ends) in FAMILIES {
        let tok = family(ends);
        let mut turn = turn();
        for id in 0..WORDS.len() as u32 {
            assert_eq!(turn.accept_token(id, &tok).0, Step::Feed(id), "{name}: ordinary text goes on");
        }
        let end = tok.n_vocab() as u32 - 1;
        assert_eq!(turn.accept_token(end, &tok).0, Step::Done, "{name}");
        assert_eq!(turn.finish(), Some(Finish::Stop), "{name}");
        assert_eq!(turn.generated(), [0, 1, 2, 3], "{name}: the end token is no part of the answer");
        assert_eq!(turn.text(), " hi<|end|>", "{name}");
    }
}
