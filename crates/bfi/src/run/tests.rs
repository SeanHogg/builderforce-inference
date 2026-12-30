//! `bfi run` on a scripted engine: what the model is given, turn by turn.

use super::*;

const TEMPLATE: &str = "{% for m in messages %}<{{ m.role }}>{{ m.content }}</{{ m.role }}>{% endfor %}\
{% if add_generation_prompt %}<assistant>{% endif %}";

/// Answers `a1`, `a2` and so on, in two pieces, and keeps what it was given.
struct Scripted {
    template: &'static str,
    /// A prompt of more bytes is over its context.
    n_ctx: usize,
    given: Vec<(String, SampleParams)>,
}

impl Scripted {
    fn new(template: &'static str) -> Self {
        Self { template, n_ctx: usize::MAX, given: Vec::new() }
    }

    fn prompts(&self) -> Vec<&str> {
        self.given.iter().map(|(prompt, _)| prompt.as_str()).collect()
    }
}

impl Talker for Scripted {
    fn template(&self) -> ChatTemplate<'_> {
        self.template.into()
    }

    fn answer(&mut self, prompt: &str, params: SampleParams, on_text: &mut dyn FnMut(&str) -> ControlFlow<()>) -> Result<String> {
        if prompt.len() > self.n_ctx {
            return Err(PromptError::OverContext { tokens: prompt.len(), n_ctx: self.n_ctx }.into());
        }
        self.given.push((prompt.to_string(), params));
        let n = self.given.len().to_string();
        for piece in ["a", n.as_str()] {
            if on_text(piece).is_break() {
                break;
            }
        }
        Ok(format!("a{n}"))
    }

    fn cut(&self) -> Option<String> {
        None
    }
}

/// The terminal's text after `input` is typed to `engine`.
fn typed(engine: &mut Scripted, raw: bool, input: &str) -> String {
    let mut out = Vec::new();
    converse(engine, &mut Talk::new(raw), input.as_bytes(), &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn regression_what_is_said_reaches_the_model_through_its_chat_template() {
    // regression: the model was given the bare text, so it went on with it and did not answer.
    let mut engine = Scripted::new(TEMPLATE);
    let mut out = Vec::new();
    say(&mut engine, &mut Talk::new(false), "hi", &mut out).unwrap();
    assert_eq!(engine.prompts(), ["<user>hi</user><assistant>"]);
    assert_eq!(out, b"a1\n");
    // Sampled as a request to `bfi serve` that names no sampling.
    let params = &engine.given[0].1;
    assert_eq!(*params, SampleParams::unasked(params.seed));
}

#[test]
fn regression_a_model_without_a_template_gets_the_prompt_serve_gives_it() {
    let mut engine = Scripted::new("");
    say(&mut engine, &mut Talk::new(false), "hi", &mut Vec::new()).unwrap();
    assert_eq!(engine.prompts(), ["user: hi\nassistant:\n"]);
}

#[test]
fn raw_gives_the_text_as_it_is_and_greedily() {
    let mut engine = Scripted::new(TEMPLATE);
    // Each line is alone, `/clear` too.
    let out = typed(&mut engine, true, "The capital\nof France\n/clear\n");
    assert_eq!(engine.prompts(), ["The capital", "of France", "/clear"]);
    assert!(engine.given.iter().all(|(_, params)| *params == SampleParams::default()));
    assert_eq!(out, "> a1\n> a2\n> a3\n> ");
}

#[test]
fn regression_a_raw_line_keeps_its_spaces_and_a_chats_message_does_not() {
    // regression: `--raw` trimmed the line, though it gives the text as it is.
    let mut engine = Scripted::new(TEMPLATE);
    typed(&mut engine, true, "  def f():\t \r\n\tx \n \t \nnever\n");
    assert_eq!(engine.prompts(), ["  def f():\t ", "\tx "], "without the line ending, until a blank line");
    let mut engine = Scripted::new(TEMPLATE);
    typed(&mut engine, true, "a\n /bye \nnever\n");
    assert_eq!(engine.prompts(), ["a"]);
    let mut engine = Scripted::new(TEMPLATE);
    typed(&mut engine, false, "  hi \r\n");
    assert_eq!(engine.prompts(), ["<user>hi</user><assistant>"]);
}

#[test]
fn regression_a_later_turn_holds_the_earlier_ones_and_starts_with_their_prompt() {
    let mut engine = Scripted::new(TEMPLATE);
    let out = typed(&mut engine, false, "one\ntwo\n/bye\nnever\n");
    let first = "<user>one</user><assistant>";
    // Starting with the first prompt is what lets the prompt cache answer for it.
    assert_eq!(engine.prompts(), [first.to_string(), format!("{first}a1</assistant><user>two</user><assistant>")]);
    assert_eq!(out, "> a1\n> a2\n> ");
}

#[test]
fn clear_starts_a_new_conversation() {
    let mut engine = Scripted::new(TEMPLATE);
    typed(&mut engine, false, "one\n/clear\ntwo\n\n");
    assert_eq!(engine.prompts(), ["<user>one</user><assistant>", "<user>two</user><assistant>"]);
}

#[test]
fn a_message_that_does_not_fit_is_taken_back_and_the_conversation_goes_on() {
    let mut engine = Scripted { n_ctx: 80, ..Scripted::new(TEMPLATE) };
    typed(&mut engine, false, &format!("one\n{}\ntwo\n", "long ".repeat(20)));
    let first = "<user>one</user><assistant>";
    assert_eq!(engine.prompts(), [first.to_string(), format!("{first}a1</assistant><user>two</user><assistant>")]);
}

#[test]
fn what_no_longer_fits_is_said_plainly() {
    let over = PromptError::OverContext { tokens: 5000, n_ctx: 4096 };
    let mut talk = Talk::new(false);
    talk.add("user", "one".into());
    talk.answered("a1".into());
    talk.add("user", "two".into());
    let why = talk.take_back(&over);
    assert!(why.contains("no longer fits") && why.contains("5000") && why.contains("4096") && why.contains("/clear"), "{why}");
    assert_eq!(talk.turns.len(), 2, "only the message that did not fit goes");
    // One message that is too long by itself: a new conversation would not help.
    let mut alone = Talk::new(false);
    alone.add("user", "long".into());
    let why = alone.take_back(&over);
    assert!(why.contains("5000") && !why.contains("/clear"), "{why}");
}

#[test]
fn an_answer_that_was_cut_says_where() {
    assert_eq!(cut_note(Finish::Stop, 10, 5, 4096), None);
    let limit = cut_note(Finish::Length, 10, 256, 4096).unwrap();
    assert!(limit.contains("256 tokens"), "{limit}");
    let full = cut_note(Finish::Length, 4000, 96, 4096).unwrap();
    assert!(full.contains("context of 4096"), "{full}");
}

#[test]
fn a_terminal_that_is_gone_ends_the_answer() {
    struct Gone;
    impl Write for Gone {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut talk = Talk::new(false);
    let e = say(&mut Scripted::new(TEMPLATE), &mut talk, "hi", &mut Gone).unwrap_err();
    assert_eq!(e.downcast_ref::<io::Error>().unwrap().kind(), io::ErrorKind::BrokenPipe);
}
