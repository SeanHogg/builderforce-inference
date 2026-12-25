//! Where a constrained [`ChatTurn`] ends: at the token that completes what was asked for, at
//! a token its grammar names, or with `length` when the budget cuts it off.

use serde_json::{json, Value};

use super::*;
use crate::engine::Verdict;
use crate::{token_pieces, PromptError, Tokenizer};

const VOCAB: [&str; 7] = ["h", "i", "{", "}", "!", " ", "<|im_end|>"];
const H: u32 = 0;
const I: u32 = 1;
const OPEN: u32 = 2;
const CLOSE: u32 = 3;
const BANG: u32 = 4;
const END: u32 = 6;

/// One turn over [`VOCAB`], whose model would say `says` (its last token over and over).
struct Case {
    request: Value,
    says: &'static [u32],
}

fn grammar(g: &str) -> Value {
    json!({ "grammar": g })
}

fn json_object() -> Value {
    json!({ "response_format": { "type": "json_object" } })
}

impl Case {
    fn turn(&self, more: Value) -> (Tokenizer, ChatTurn) {
        let mut request = json!({ "messages": [{ "role": "user", "content": "hi" }], "temperature": 0, "max_tokens": 12 });
        for fields in [&self.request, &more] {
            request.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
        }
        let mut plan = ChatRequest::from_json(&request.to_string()).unwrap().plan(None).unwrap();
        plan.params.grammar = request["grammar"].as_str().map(String::from);
        let tok = Tokenizer::from_parts(VOCAB.map(String::from).to_vec(), vec![]);
        (tok, ChatTurn::new(&plan, &[H], 100, "c".into(), 0).unwrap())
    }

    /// The reply's text and why it ended, the same streamed as whole.
    fn run(&self, more: Value) -> (String, String) {
        let answers = [false, true].map(|stream| {
            let mut fields = more.clone();
            fields["stream"] = stream.into();
            let (tok, mut turn) = self.turn(fields);
            let pieces = token_pieces(&tok);
            let mut chunks: Vec<Value> = Vec::new();
            for i in 0.. {
                let (step, new) = turn.step(&self.logits(i), &tok, &pieces).unwrap();
                chunks.extend(new.iter().map(|c| serde_json::from_str::<Value>(c).unwrap()));
                if step == Step::Done {
                    break;
                }
            }
            let choice = |v: &Value, at: &str| v["choices"][0].pointer(at).and_then(Value::as_str).map(String::from);
            if stream {
                let text = chunks.iter().filter_map(|c| choice(c, "/delta/content")).collect();
                (text, chunks.iter().find_map(|c| choice(c, "/finish_reason")).expect("a finish reason"))
            } else {
                let done = serde_json::from_str(&turn.completion_json()).unwrap();
                (choice(&done, "/message/content").unwrap(), choice(&done, "/finish_reason").unwrap())
            }
        });
        assert_eq!(answers[0], answers[1], "streamed as whole");
        let [answer, _] = answers;
        answer
    }

    /// The model's choice at step `i`, every other token as likely as the next.
    fn logits(&self, i: usize) -> Vec<f32> {
        let mut logits = vec![0.0; VOCAB.len()];
        logits[*self.says.get(i).or(self.says.last()).unwrap() as usize] = 10.0;
        logits
    }
}

fn ends(text: &str, reason: &str) -> (String, String) {
    (text.into(), reason.into())
}

#[test]
fn regression_a_constrained_reply_stops_where_it_is_complete() {
    // regression: the end token was masked too, so a complete reply was padded with token 0
    // or blanks up to `max_tokens` and said `length`.
    let literal = Case { request: grammar(r#"root ::= "hi""#), says: &[H, I, END] };
    assert_eq!(literal.run(json!({})), ends("hi", "stop"));
    assert_eq!(literal.run(json!({ "max_tokens": 2 })), ends("hi", "stop"), "complete at the budget");
    let object = Case { request: json_object(), says: &[OPEN, CLOSE, BANG] };
    assert_eq!(object.run(json!({})), ends("{}", "stop"));
    let nothing = Case { request: grammar(r#"root ::= """#), says: &[H] };
    assert_eq!(nothing.run(json!({})), ends("", "stop"));
}

#[test]
fn regression_no_end_token_cuts_a_constrained_reply_short() {
    // regression: inside a JSON string or object the end marker passed as text.
    let object = Case { request: json_object(), says: &[OPEN, END] };
    let (text, reason) = object.run(json!({ "max_tokens": 5 }));
    assert_eq!(reason, "length");
    assert!(text.starts_with('{') && !text.contains("im_end"), "{text}");
    let literal = Case { request: grammar(r#"root ::= "hi""#), says: &[END] };
    assert_eq!(literal.run(json!({})), ends("hi", "stop"));
    assert_eq!(literal.run(json!({ "max_tokens": 1 })), ends("h", "length"));
}

#[test]
fn regression_a_grammar_that_may_stop_or_continue_does_either() {
    let either = |says| Case { request: grammar("root ::= id(0) | id(6)"), says };
    assert_eq!(either(&[H, H, END]).run(json!({})), ends("hh", "stop"));
    assert_eq!(either(&[H]).run(json!({ "max_tokens": 3 })), ends("hhh", "length"));
}

#[test]
fn regression_a_constraint_that_allows_no_token_is_an_error_not_token_0() {
    for request in [grammar(r#"root ::= "x""#), grammar(r#"root ::= "hx""#), grammar("root ::= id(99)")] {
        let case = Case { request, says: &[H] };
        let (tok, mut turn) = case.turn(json!({}));
        let pieces = token_pieces(&tok);
        let refused = (0..3).find_map(|i| turn.step(&case.logits(i), &tok, &pieces).err());
        assert!(matches!(refused, Some(PromptError::Unsatisfiable)), "{:?}", case.request);
        assert!(turn.judge_draft(&case.logits(0), &tok, &pieces, H).is_err());
    }
}

#[test]
fn regression_a_drafted_end_token_is_rejected_before_the_reply_is_complete() {
    let case = Case { request: grammar(r#"root ::= "hi""#), says: &[END] };
    let (tok, mut turn) = case.turn(json!({}));
    let pieces = token_pieces(&tok);
    assert_eq!(turn.judge_draft(&case.logits(0), &tok, &pieces, END).unwrap(), Verdict::Reject(H));
    assert_eq!(turn.accept_token(H, &tok).0, Step::Feed(H));
    assert_eq!(turn.judge_draft(&case.logits(1), &tok, &pieces, I).unwrap(), Verdict::Accept);
    assert_eq!(turn.accept_token(I, &tok).0, Step::Done);
    assert_eq!(turn.finish(), Some(Finish::Stop));
}
