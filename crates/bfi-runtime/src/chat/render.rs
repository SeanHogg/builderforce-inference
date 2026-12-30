//! The one render of a conversation with a model's template, for every host.

use anyhow::Result;
use minijinja::{context, Environment, Value};

use super::{arguments, fold, limits, ChatTemplate, TemplateLimits};
use crate::prompt_error::PromptError;

pub(super) struct Rendered {
    pub(super) text: String,
    /// Whether the template took the conversation only as [`fold::fold`] made it.
    pub(super) folded: bool,
}

/// The template's text for `messages`. Where it refuses them (`raise_exception`), it gets
/// `retry`'s values folded, once, with what the first render left of `limits`. A second refusal, or any failure
/// but a limit, leaves the first refusal as the answer.
pub(super) fn render(
    limits: TemplateLimits,
    template: ChatTemplate,
    messages: Value,
    retry: impl FnOnce() -> Value,
    tools: Option<&serde_json::Value>,
    add_generation_prompt: bool,
) -> Result<Rendered> {
    let mut env = Environment::new();
    let room = limits::bound(&mut env, limits);
    // What chat templates are written for: transformers and llama.cpp set both. A trailing
    // newline of the template is dropped by default here, as in Jinja2.
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    crate::jinja_compat::install(&mut env, room);
    env.add_template("chat", template.source)?;
    let tools = tools
        .filter(|t| t.as_array().is_some_and(|a| !a.is_empty()))
        .map(Value::from_serialize);
    let messages = arguments::for_template(&mut env, "chat", limits, messages);
    let mut left = limits;
    let mut attempt = |messages: Value, folded: bool| -> Result<Rendered> {
        env.set_fuel(Some(left.instructions));
        let context = context! {
            messages => messages,
            tools => tools.clone(),
            add_generation_prompt => add_generation_prompt,
            bos_token => template.bos,
            eos_token => template.eos,
        };
        let text = limits::render(&env.get_template("chat")?, context, limits, &mut left)?;
        Ok(Rendered { text: template.without_added_tokens(text), folded })
    };
    let refused = match attempt(messages, false) {
        Err(e) if matches!(e.downcast_ref(), Some(PromptError::Refused(_))) => e,
        done => return done,
    };
    let Some(folded) = fold::fold(&retry()) else {
        return Err(refused);
    };
    attempt(folded, true).map_err(|e| match e.downcast_ref() {
        Some(PromptError::Template(_)) => e,
        _ => refused,
    })
}
