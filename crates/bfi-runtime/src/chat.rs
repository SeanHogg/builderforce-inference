//! Chat-template rendering (`tokenizer.chat_template`, minijinja) with fallbacks.
//!
//! A template that refuses the conversation (`raise_exception`) gets it once more, folded into
//! the turns most templates take; a second refusal is a refusal of the prompt, for the first
//! reason. For a template that cannot run, the order is: the GGUF's own template (with [`crate::jinja_compat`] shims) →
//! ChatML when the template is ChatML-shaped but uses Jinja we cannot run →
//! `role: content` lines.

use anyhow::Result;
use minijinja::Value;
use serde::Serialize;

use crate::prompt_error::PromptError;

mod arguments;
mod fold;
mod limits;
mod render;

pub use limits::TemplateLimits;
pub(crate) use limits::Room;
use limits::LIMITS;

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// A model's chat template and what rendering it takes from the vocabulary:
/// [`crate::Tokenizer::model_chat_template`]. A `&str` converts to a template of no model,
/// whose `bos_token` and `eos_token` are empty; `None` and `""` are no template.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChatTemplate<'a> {
    pub(crate) source: &'a str,
    /// The text of the model's BOS / EOS token, `""` for a model without one.
    pub(crate) bos: &'a str,
    pub(crate) eos: &'a str,
    /// Whether the tokenizer puts a BOS before / an EOS after the prompt itself.
    pub(crate) add_bos: bool,
    pub(crate) add_eos: bool,
}

impl<'a> From<&'a str> for ChatTemplate<'a> {
    fn from(source: &'a str) -> Self {
        Self { source, ..Self::default() }
    }
}

impl<'a> From<Option<&'a str>> for ChatTemplate<'a> {
    fn from(source: Option<&'a str>) -> Self {
        source.unwrap_or_default().into()
    }
}

impl ChatTemplate<'_> {
    pub(crate) fn is_empty(&self) -> bool {
        self.source.trim().is_empty()
    }

    /// `rendered` without the BOS / EOS the tokenizer is about to add, as llama.cpp's
    /// `common_chat_template_direct_apply` does it. The template gets the real tokens, since
    /// it may also put them between turns, and only a second copy at the edge is dropped.
    /// With `add_bos` off, the template's own BOS is the only one and stays.
    fn without_added_tokens(&self, mut rendered: String) -> String {
        if self.add_bos && rendered.starts_with(self.bos) {
            rendered.drain(..self.bos.len());
        }
        if self.add_eos && rendered.ends_with(self.eos) {
            rendered.truncate(rendered.len() - self.eos.len());
        }
        rendered
    }

    /// The prompt for `messages`. `retry` is the same conversation as folding needs it, made
    /// only where the template refuses the first. Where there is no template, or this engine cannot run it,
    /// `builtin` makes it then, and the prompt says why it did. A template that refuses the
    /// conversation, folded too, is an error, since any other prompt is one the model was not
    /// made for, and so is a render over [`LIMITS`]: another try would cost as much.
    pub(crate) fn prompt(
        self,
        messages: impl FnOnce() -> Value,
        retry: impl FnOnce() -> Value,
        tools: Option<&serde_json::Value>,
        builtin: impl FnOnce() -> String,
    ) -> Result<ChatPrompt, PromptError> {
        if self.is_empty() {
            return Ok(ChatPrompt { text: builtin(), warning: None, folded: false });
        }
        let failure = match render::render(LIMITS, self, messages(), retry, tools, true) {
            Ok(render::Rendered { text, folded }) => return Ok(ChatPrompt { text, warning: None, folded }),
            Err(e) => match e.downcast::<PromptError>() {
                Ok(refused) => return Err(refused),
                Err(failure) => failure,
            },
        };
        let format = if is_chatml(self.source) { "ChatML" } else { "`role: content` lines" };
        let warning = format!("the model's chat template failed, so the prompt is {format}: {failure:#}");
        Ok(ChatPrompt { text: builtin(), warning: Some(warning), folded: false })
    }
}

/// What a model is given for a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatPrompt {
    pub text: String,
    /// Why it is not the model's own template's, for the host to report ([`OnceReport`]):
    /// this crate has no log that every host reads.
    pub warning: Option<String>,
    /// Whether the template refused the conversation and `text` is its render of the folded
    /// one: `system` and `tool` turns as labeled user text, no role twice in a row.
    pub folded: bool,
}

/// Lets the first warning of a loaded model through. A template that fails does so at every
/// request.
#[derive(Debug, Default)]
pub struct OnceReport(bool);

impl OnceReport {
    pub fn report(&mut self, warning: Option<String>, to: impl FnOnce(&str)) {
        if let Some(warning) = warning.filter(|_| !self.0) {
            self.0 = true;
            to(&warning);
        }
    }
}

/// Render `template` over `messages`. Empty template falls back to `role: content\n`.
pub fn apply_chat_template<'a>(
    template: impl Into<ChatTemplate<'a>>,
    messages: &[ChatMessage],
    add_generation_prompt: bool,
) -> Result<String> {
    let template = template.into();
    if template.is_empty() {
        return Ok(naive_prompt(messages, add_generation_prompt));
    }
    render_template(template, Value::from_serialize(messages), None, add_generation_prompt)
}

/// Full OpenAI-shaped render: `messages` keep `tool_calls` / `tool_call_id` /
/// `name`, and `tools` is exposed to the template (Qwen3 renders its own
/// `<tools>` block and expects `<tool_call>` output). The result is for
/// `Tokenizer::encode` with `add_special`, which adds the BOS the model asks for.
/// A template that refuses `messages` renders them folded ([`ChatPrompt::folded`]).
pub fn render_template<'a>(
    template: impl Into<ChatTemplate<'a>>,
    messages: Value,
    tools: Option<&serde_json::Value>,
    add_generation_prompt: bool,
) -> Result<String> {
    render_within(LIMITS, template.into(), messages, tools, add_generation_prompt)
}

fn render_within(
    limits: TemplateLimits,
    template: ChatTemplate,
    messages: Value,
    tools: Option<&serde_json::Value>,
    add_generation_prompt: bool,
) -> Result<String> {
    let again = messages.clone();
    render::render(limits, template, messages, move || again, tools, add_generation_prompt).map(|rendered| rendered.text)
}

/// The prompt a model sees for `messages`: the GGUF template when it renders, else
/// [`builtin_prompt`] and a warning.
pub fn chat_prompt<'a>(template: impl Into<ChatTemplate<'a>>, messages: &[ChatMessage]) -> Result<ChatPrompt, PromptError> {
    let template = template.into();
    let values = || Value::from_serialize(messages);
    template.prompt(values, values, None, || builtin_prompt(template, messages))
}

/// [`chat_prompt`] for a command-line tool: what went wrong is on stderr, and where a server
/// refuses, it goes on with [`builtin_prompt`].
pub fn render_prompt<'a>(template: impl Into<ChatTemplate<'a>>, messages: &[ChatMessage]) -> String {
    let template = template.into();
    let prompt = chat_prompt(template, messages)
        .unwrap_or_else(|e| ChatPrompt { text: builtin_prompt(template, messages), warning: Some(e.to_string()), folded: false });
    if let Some(warning) = prompt.warning {
        eprintln!("bfi: {warning}");
    }
    prompt.text
}

/// The prompt without the template's help: ChatML for a ChatML-shaped template, else
/// `role: content` lines.
pub(crate) fn builtin_prompt(template: ChatTemplate, messages: &[ChatMessage]) -> String {
    if is_chatml(template.source) {
        chatml_prompt(messages)
    } else {
        naive_prompt(messages, true)
    }
}

/// Template uses `<|im_start|>` / `<|im_end|>` (Qwen, Bonsai, many others).
fn is_chatml(template: &str) -> bool {
    template.contains("<|im_start|>")
}

/// `<|im_start|>{role}\n{content}<|im_end|>\n` per message, then the assistant header.
pub fn chatml_prompt(messages: &[ChatMessage]) -> String {
    turns(messages, ["<|im_start|>", "\n", "<|im_end|>\n"], Some("<|im_start|>assistant\n"))
}

/// `{role}: {content}\n` per message, then `assistant:\n` when `add_generation_prompt`.
pub fn naive_prompt(messages: &[ChatMessage], add_generation_prompt: bool) -> String {
    turns(messages, ["", ": ", "\n"], add_generation_prompt.then_some("assistant:\n"))
}

/// `{open}{role}{between}{content}{close}` per message, then `generation` if any — the
/// one renderer behind the built-in prompt formats.
fn turns(messages: &[ChatMessage], [open, between, close]: [&str; 3], generation: Option<&str>) -> String {
    let mut s = String::new();
    for m in messages {
        s.push_str(open);
        s.push_str(&m.role);
        s.push_str(between);
        s.push_str(&m.content);
        s.push_str(close);
    }
    if let Some(g) = generation {
        s.push_str(g);
    }
    s
}

#[cfg(test)]
mod fold_tests;
#[cfg(test)]
mod real_templates;
#[cfg(test)]
mod limits_tests;
#[cfg(test)]
mod moe_template_tests;
#[cfg(test)]
mod template_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn user(c: &str) -> ChatMessage {
        ChatMessage {
            role: "user".into(),
            content: c.into(),
        }
    }

    #[test]
    fn tiny_jinja() {
        let t = "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}";
        let out = apply_chat_template(t, &[user("hi")], false).unwrap();
        assert_eq!(out, "user:hi\n");
    }

    #[test]
    fn empty_template_fallback() {
        let out = apply_chat_template("", &[user("hi")], true).unwrap();
        assert_eq!(out, "user: hi\nassistant:\n");
    }

    #[test]
    fn chatml_fallback_when_template_cannot_render() {
        let broken = "<|im_start|>{% for m in messages %}{{ m.nope( }}{% endfor %}";
        let out = render_prompt(Some(broken), &[user("hi")]);
        assert_eq!(out, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn qwen_style_template_with_tools_and_pycompat() {
        let t = "{% if tools %}<tools>{% for t in tools %}{{ t | tojson }}{% endfor %}</tools>\n{% endif %}\
{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.content is string and m.content.startswith('<tool_response>') %}TR{% else %}{{ m.content }}{% endif %}<|im_end|>\n{% endfor %}\
{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        let tools = serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
        let msgs = Value::from_serialize(serde_json::json!([
            {"role": "user", "content": "hi"},
            {"role": "tool", "content": "<tool_response>x</tool_response>"}
        ]));
        let out = render_template(t, msgs, Some(&tools), true).unwrap();
        assert!(out.starts_with("<tools>{"), "{out}");
        assert!(out.contains("\"name\":\"f\""), "{out}");
        assert!(out.contains("<|im_start|>tool\nTR<|im_end|>"), "{out}");
        assert!(out.ends_with("<|im_start|>assistant\n"), "{out}");
    }

    #[test]
    fn regression_builtin_formats_render_through_one_turn_renderer() {
        let msgs = [
            ChatMessage { role: "system".into(), content: "be brief".into() },
            user("hi"),
        ];
        assert_eq!(
            chatml_prompt(&msgs),
            "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(naive_prompt(&msgs, true), "system: be brief\nuser: hi\nassistant:\n");
        assert_eq!(naive_prompt(&msgs, false), "system: be brief\nuser: hi\n");
        assert_eq!(chatml_prompt(&[]), "<|im_start|>assistant\n");
    }
}
