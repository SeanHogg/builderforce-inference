//! `bfi run`: a chat with one model in the terminal, or one prompt and its answer.
//!
//! What is said goes through the model's chat template with [`chat_prompt`], the function
//! `bfi serve` renders with, and is sampled as a request that names no sampling is
//! ([`SampleParams::unasked`]). With `--raw` the model is given the text as it is, greedily:
//! for a base model, or a benchmark that needs an exact prompt.

use std::io::{self, BufRead, Write};
use std::ops::ControlFlow;

use anyhow::{anyhow, Result};
use bfi_runtime::openai::Finish;
use bfi_runtime::serve_metrics::{timed_generate, timed_load, ServeMetrics};
use bfi_runtime::{
    chat_prompt, fresh_seed, ChatMessage, ChatPrompt, ChatTemplate, Engine, OnceReport, PromptError, SampleParams,
};

use crate::cli::EngineFlags;
use crate::commands::{load_error, report_device};
use crate::store::resolve_local_model;

#[cfg(test)]
mod tests;

pub fn run(model: &str, prompt: Option<&str>, flags: &EngineFlags, metrics_json: bool, raw: bool) -> Result<()> {
    let local = resolve_local_model(model)?;
    crate::tune::init_pool(&local, flags);
    let path = &local.path;
    let opts = local.options(flags);
    match &opts.lora_adapter {
        Some(a) => eprintln!("loading {} with adapter {}", path.display(), a.dir.display()),
        None => eprintln!("loading {}", path.display()),
    }
    let mut talk = Talk::new(raw);
    if metrics_json {
        let said = prompt.ok_or_else(|| anyhow!("--metrics-json times a one-shot run: give a prompt"))?;
        let (mut engine, load_ms) = timed_load(path, opts).map_err(|e| load_error(path, e))?;
        report_device("bfi", &engine);
        let prompt = talk.prompt(engine.template(), said)?;
        let run = timed_generate(&mut engine, &prompt, talk.params())?;
        // The completion goes to stderr so stdout is the one JSON object.
        eprintln!("{}", run.text);
        println!("{}", ServeMetrics::of(load_ms, &engine, &run).to_json(&local.span_extra(model)));
        return Ok(());
    }
    let mut engine = Engine::load_with(path, opts).map_err(|e| load_error(path, e))?;
    report_device("bfi", &engine);
    // Only --metrics-json above consumes GPU timestamp queries.
    engine.set_device_metering(false);
    let mut out = io::stdout().lock();
    match prompt {
        Some(said) => say(&mut engine, &mut talk, said, &mut out),
        None => {
            eprintln!("bfi chat: /clear starts a new conversation, an empty line or /bye quits");
            converse(&mut engine, &mut talk, io::stdin().lock(), &mut out)
        }
    }
}

/// What a chat needs of a loaded engine: [`Engine`], or a scripted one in tests.
trait Talker {
    fn template(&self) -> ChatTemplate<'_>;
    /// [`Engine::generate_text_stream`].
    fn answer(&mut self, prompt: &str, params: SampleParams, on_text: &mut dyn FnMut(&str) -> ControlFlow<()>) -> Result<String>;
    /// Why the last answer ends before the model ended it, if it does.
    fn cut(&self) -> Option<String>;
}

impl Talker for Engine {
    fn template(&self) -> ChatTemplate<'_> {
        self.tokenizer().model_chat_template()
    }

    fn answer(&mut self, prompt: &str, params: SampleParams, on_text: &mut dyn FnMut(&str) -> ControlFlow<()>) -> Result<String> {
        self.generate_text_stream(prompt, params, on_text)
    }

    fn cut(&self) -> Option<String> {
        cut_note(self.last_finish(), self.last_prompt_tokens(), self.last_generated_tokens(), self.n_ctx())
    }
}

fn cut_note(finish: Finish, prompt: usize, generated: usize, n_ctx: usize) -> Option<String> {
    if finish != Finish::Length {
        return None;
    }
    Some(if prompt + generated >= n_ctx {
        format!("the answer is cut here: the model's context of {n_ctx} tokens is full")
    } else {
        format!("the answer is cut here, at {generated} tokens")
    })
}

/// What the model is given for what is said: the whole conversation through its template, or
/// with `--raw` each text alone, as it is.
struct Talk {
    raw: bool,
    turns: Vec<ChatMessage>,
    warning: OnceReport,
}

impl Talk {
    fn new(raw: bool) -> Self {
        Self { raw, turns: Vec::new(), warning: OnceReport::default() }
    }

    /// The prompt for `said`, which joins the conversation. Every earlier turn is in it, so
    /// the prompt cache has the start of it already.
    fn prompt(&mut self, template: ChatTemplate<'_>, said: &str) -> Result<String, PromptError> {
        if self.raw {
            return Ok(said.to_string());
        }
        self.add("user", said.to_string());
        let ChatPrompt { text, warning, .. } = chat_prompt(template, &self.turns)?;
        self.warning.report(warning, |why| eprintln!("bfi: {why}"));
        Ok(text)
    }

    fn params(&self) -> SampleParams {
        if self.raw {
            SampleParams::default()
        } else {
            SampleParams::unasked(fresh_seed())
        }
    }

    fn answered(&mut self, answer: String) {
        if !self.raw {
            self.add("assistant", answer);
        }
    }

    fn add(&mut self, role: &str, content: String) {
        self.turns.push(ChatMessage { role: role.into(), content });
    }

    /// Take back what was said last, which `why` kept from the model, and say so.
    fn take_back(&mut self, why: &PromptError) -> String {
        self.turns.pop();
        match why {
            PromptError::OverContext { tokens, n_ctx } if !self.turns.is_empty() => format!(
                "the conversation no longer fits: with this message it is {tokens} tokens, and the model's context of \
                 {n_ctx} has no room left for an answer. The message was not sent; /clear starts a new conversation"
            ),
            other => format!("the message was not sent: {other}"),
        }
    }
}

/// Say `said`, and write the answer to `out` as the model gives it.
fn say(engine: &mut impl Talker, talk: &mut Talk, said: &str, out: &mut impl Write) -> Result<()> {
    let prompt = talk.prompt(engine.template(), said)?;
    let mut written: io::Result<()> = Ok(());
    let answer = engine.answer(&prompt, talk.params(), &mut |piece| {
        written = out.write_all(piece.as_bytes()).and_then(|()| out.flush());
        if written.is_ok() {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    })?;
    written?;
    writeln!(out)?;
    if let Some(why) = engine.cut() {
        eprintln!("bfi: {why}");
    }
    talk.answered(answer);
    Ok(())
}

/// A message a line, until a blank one or `/bye`. With `--raw` a message is the line as it was
/// typed, spaces and all, without its line ending. A message the model cannot be given is taken back
/// and the conversation goes on; any other failure ends it.
fn converse(engine: &mut impl Talker, talk: &mut Talk, input: impl BufRead, out: &mut impl Write) -> Result<()> {
    let mut lines = input.lines();
    loop {
        write!(out, "> ")?;
        out.flush()?;
        let Some(line) = lines.next() else {
            return Ok(());
        };
        let line = line?;
        match line.trim() {
            "" | "/bye" | "/exit" => return Ok(()),
            "/clear" if !talk.raw => talk.turns.clear(),
            trimmed => {
                let said = if talk.raw { line.as_str() } else { trimmed };
                if let Err(e) = say(engine, talk, said, out) {
                    let Some(why) = e.downcast_ref::<PromptError>() else {
                        return Err(e);
                    };
                    eprintln!("bfi: {}", talk.take_back(why));
                }
            }
        }
    }
}
