//! Whether a GGUF's chat template renders the tools it is offered, for CI's report
//! (`scripts/family-check.mjs`):
//!
//! `cargo run --release -p bfi-runtime --example template_tools -- <gguf>`
//!
//! Reads the header only. Renders one synthetic tool with `render_template` on a few chat
//! shapes and prints one line: per outcome, the shapes that had it, or `no template`.
//! The outcomes are of these probes alone: a template may render tools for another chat.

use anyhow::{anyhow, Context};
use bfi_gguf::ModelHeader;
use bfi_runtime::{render_template, ChatMessage, ChatTemplate, Tokenizer};
use minijinja::Value;

/// Neither is in any template or message here, so a render that has one took it from `tools`.
const TOOL_NAME: &str = "bfi_probe_tool_zq7x";
const TOOL_DESCRIPTION: &str = "Reports the reading of the zq7x probe lantern.";

/// The most characters of a failure's reason in the line.
const REASON_CHARS: usize = 120;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    /// The name and the description are both in the prompt.
    Rendered,
    NameOnly,
    DescriptionOnly,
    NeverObserved,
    Failed,
}

impl Outcome {
    fn of(prompt: &str) -> Self {
        match (prompt.contains(TOOL_NAME), prompt.contains(TOOL_DESCRIPTION)) {
            (true, true) => Self::Rendered,
            (true, false) => Self::NameOnly,
            (false, true) => Self::DescriptionOnly,
            (false, false) => Self::NeverObserved,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Rendered => "rendered",
            Self::NameOnly => "rendered (name only)",
            Self::DescriptionOnly => "rendered (description only)",
            Self::NeverObserved => "never observed (in these probes)",
            Self::Failed => "refuses/errors",
        }
    }
}

struct Probe {
    shape: &'static str,
    outcome: Outcome,
    /// Why the render failed.
    why: Option<String>,
}

/// The chats the tool is offered in, each one a reply is asked for.
fn shapes() -> [(&'static str, Vec<ChatMessage>); 3] {
    let say = |role: &str, content: &str| ChatMessage { role: role.into(), content: content.into() };
    let system = say("system", "You are a helpful assistant.");
    let user = say("user", "What is the reading?");
    [
        ("user", vec![user.clone()]),
        ("system+user", vec![system, user.clone()]),
        ("multi-turn", vec![user, say("assistant", "Which one?"), say("user", "The first.")]),
    ]
}

fn offered_tools() -> serde_json::Value {
    serde_json::json!([{
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": TOOL_DESCRIPTION,
            "parameters": { "type": "object", "properties": {} },
        },
    }])
}

/// `why` as one short code span: a template's own words must not become the summary's markup.
fn reason(why: &str) -> String {
    let line = why.split_whitespace().collect::<Vec<_>>().join(" ").replace('`', "'");
    let cut: String = line.chars().take(REASON_CHARS).collect();
    let more = if cut.len() < line.len() { "..." } else { "" };
    format!("`{cut}{more}`")
}

fn probe(template: ChatTemplate) -> Vec<Probe> {
    let tools = offered_tools();
    shapes()
        .into_iter()
        .map(|(shape, messages)| {
            match render_template(template, Value::from_serialize(&messages), Some(&tools), true) {
                Ok(prompt) => Probe { shape, outcome: Outcome::of(&prompt), why: None },
                Err(e) => Probe { shape, outcome: Outcome::Failed, why: Some(reason(&format!("{e:#}"))) },
            }
        })
        .collect()
}

/// `<outcome>: <shapes>` for each outcome, in the order it first came up; a failure's with
/// the first reason.
fn summary(probes: &[Probe]) -> String {
    let mut parts = Vec::new();
    for (i, first) in probes.iter().enumerate() {
        if probes[..i].iter().any(|p| p.outcome == first.outcome) {
            continue;
        }
        let shapes: Vec<&str> = probes.iter().filter(|p| p.outcome == first.outcome).map(|p| p.shape).collect();
        let why = first.why.as_ref().map(|why| format!(" ({why})")).unwrap_or_default();
        parts.push(format!("{}: {}{why}", first.outcome.label(), shapes.join(", ")));
    }
    parts.join("; ")
}

/// The line for the GGUF at `path`.
fn report(path: &str) -> anyhow::Result<String> {
    let header = ModelHeader::open(path).with_context(|| format!("open {path}"))?;
    let tokenizer = Tokenizer::from_header(&header)?;
    if tokenizer.chat_template().unwrap_or_default().trim().is_empty() {
        return Ok("no template".into());
    }
    Ok(summary(&probe(tokenizer.model_chat_template())))
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).ok_or_else(|| anyhow!("usage: template_tools <gguf>"))?;
    println!("{}", report(&path)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use bfi_gguf::writer::write_gguf;
    use bfi_gguf::MetaValue;

    const RENDERS: &str = "{% for t in tools %}{{ t | tojson }}{% endfor %}";

    fn line(template: &str) -> String {
        summary(&probe(template.into()))
    }

    /// [`report`] of a model file with a one-token vocabulary and `template`.
    fn report_of(template: Option<&str>) -> String {
        let tokens = MetaValue::Array(vec![MetaValue::String("a".into())]);
        let mut meta = BTreeMap::from([("tokenizer.ggml.tokens".to_string(), tokens)]);
        if let Some(t) = template {
            meta.insert("tokenizer.chat_template".into(), MetaValue::String(t.into()));
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.gguf");
        std::fs::write(&path, write_gguf(&meta, &[]).unwrap()).unwrap();
        report(path.to_str().unwrap()).unwrap()
    }

    #[test]
    fn the_outcome_is_what_of_the_tool_the_prompt_has() {
        assert_eq!(Outcome::of(&format!("{TOOL_NAME} {TOOL_DESCRIPTION}")), Outcome::Rendered);
        assert_eq!(Outcome::of(TOOL_NAME), Outcome::NameOnly);
        assert_eq!(Outcome::of(TOOL_DESCRIPTION), Outcome::DescriptionOnly);
        assert_eq!(Outcome::of("hi"), Outcome::NeverObserved);
    }

    #[test]
    fn no_message_holds_a_marker() {
        for (shape, messages) in shapes() {
            let held = |m: &ChatMessage| m.content.contains(TOOL_NAME) || m.content.contains(TOOL_DESCRIPTION);
            assert!(!messages.iter().any(held), "{shape}");
        }
    }

    #[test]
    fn a_reason_is_one_bounded_code_span() {
        assert_eq!(reason("a `b`\n  <c>"), "`a 'b' <c>`");
        assert_eq!(reason(&"é".repeat(REASON_CHARS + 1)), format!("`{}...`", "é".repeat(REASON_CHARS)));
    }

    #[test]
    fn a_template_that_renders_tools_is_rendered() {
        assert_eq!(report_of(Some(RENDERS)), "rendered: user, system+user, multi-turn");
    }

    #[test]
    fn a_template_that_ignores_tools_is_never_observed() {
        let ignores = "{% for m in messages %}{{ m.content }}{% endfor %}";
        assert_eq!(line(ignores), "never observed (in these probes): user, system+user, multi-turn");
    }

    #[test]
    fn a_name_without_its_description_is_said_so() {
        let names = "{% for t in tools %}{{ t.function.name }}{% endfor %}";
        assert_eq!(line(names), "rendered (name only): user, system+user, multi-turn");
    }

    #[test]
    fn each_shape_has_its_own_outcome() {
        let with_system = "{% if messages[0].role == 'system' %}{{ tools | tojson }}{% endif %}ok";
        assert_eq!(line(with_system), "never observed (in these probes): user, multi-turn; rendered: system+user");
    }

    #[test]
    fn a_refusal_gives_its_reason() {
        let got = line("{{ raise_exception('no tools here') }}");
        assert!(got.starts_with("refuses/errors: user, system+user, multi-turn (`"), "{got}");
        assert!(got.contains("no tools here"), "{got}");
    }

    #[test]
    fn a_template_that_cannot_run_is_an_error_not_a_fallback() {
        let got = line("<|im_start|>{% for m in messages %}{{ m.nope( }}{% endfor %}");
        assert!(got.starts_with("refuses/errors: user, system+user, multi-turn (`"), "{got}");
    }

    #[test]
    fn a_refused_shape_leaves_the_others_their_outcomes() {
        // `system+user` folds into one turn, which the template takes.
        let one_turn = "{% if messages | length > 1 %}{{ raise_exception('one turn') }}{% endif %}{{ tools | tojson }}";
        let got = line(one_turn);
        assert!(got.starts_with("rendered: user, system+user; refuses/errors: multi-turn (`"), "{got}");
    }

    #[test]
    fn a_model_without_a_template_is_its_own_outcome() {
        assert_eq!(report_of(None), "no template");
        assert_eq!(report_of(Some("  \n")), "no template");
    }
}
