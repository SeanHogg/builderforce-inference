//! Chat templates rendered as llama.cpp and transformers render them (OWN-G034). The
//! expected text for the templates and the whitespace shapes is Jinja2 3.1.6's, with
//! transformers' settings (`trim_blocks`, `lstrip_blocks`).

use std::collections::BTreeMap;

use bfi_gguf::{writer::write_gguf, MetaValue, ModelHeader};

use super::real_templates::BONSAI;
use super::*;
use crate::openai::ChatRequest;
use crate::tokenize::Tokenizer;

const BOS: u32 = 1;

/// Tags on lines of their own, and the EOS after every turn.
const TAG_LINES: &str = r"{# Each turn opens with its role. #}
{% for m in messages %}
{{ '<|' ~ m.role ~ '|>\n' ~ m.content ~ eos_token }}
{% if loop.last and add_generation_prompt %}
{{ '<|assistant|>' }}
{% endif %}
{% endfor %}";

/// ChatML on one line, with a system turn of its own where a conversation has none.
const ONE_LINE: &str = r"{% if messages[0].role != 'system' %}{{ '<|im_start|>system\nAnswer in one line.<|im_end|>\n' }}{% endif %}{% for m in messages %}{{ '<|im_start|>' ~ m.role ~ '\n' ~ m.content ~ '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

/// Begins with the BOS; role tags around every turn.
const BOS_FIRST: &str = r"{{ bos_token }}{% for m in messages %}{{ '<|' ~ m.role ~ '|>\n' ~ m.content ~ '<|end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}";

/// Trims around every tag, refuses a role it does not know, and ends in a newline.
const TRIMMED: &str = r"{{ bos_token }}
{%- for m in messages -%}
    {%- if m.role not in ['system', 'user', 'assistant'] -%}
        {{ raise_exception('no such role: ' ~ m.role) }}
    {%- endif -%}
    {{ '[' ~ m.role ~ '] ' ~ m.content | trim ~ '\n' }}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{ '[assistant] ' }}
{%- endif -%}
";

fn conversation(turns: &[(&str, &str)]) -> Vec<ChatMessage> {
    turns.iter().map(|(role, content)| ChatMessage { role: role.to_string(), content: content.to_string() }).collect()
}

/// `source` for a model with these BOS / EOS texts whose tokenizer adds the BOS or not.
fn template<'a>(source: &'a str, bos: &'a str, eos: &'a str, add_bos: bool) -> ChatTemplate<'a> {
    ChatTemplate { source, bos, eos, add_bos, add_eos: false }
}

/// A SentencePiece vocab (`<unk>`, `<s>`, `</s>`) with `source` as its chat template.
fn tokenizer(source: &str, extra: &[(&str, MetaValue)]) -> Tokenizer {
    let array = |items: Vec<MetaValue>| MetaValue::Array(items);
    let mut meta: BTreeMap<String, MetaValue> = BTreeMap::new();
    meta.insert("tokenizer.ggml.model".into(), MetaValue::String("llama".into()));
    let tokens = ["<unk>", "<s>", "</s>", "h", "i"];
    meta.insert("tokenizer.ggml.tokens".into(), array(tokens.map(|t| MetaValue::String(t.into())).to_vec()));
    meta.insert("tokenizer.ggml.token_type".into(), array([2, 3, 3, 1, 1].map(MetaValue::I32).to_vec()));
    meta.insert("tokenizer.ggml.scores".into(), array([0.0f32; 5].map(MetaValue::F32).to_vec()));
    meta.insert("tokenizer.chat_template".into(), MetaValue::String(source.into()));
    for (key, value) in extra {
        meta.insert(key.to_string(), value.clone());
    }
    let header = ModelHeader::from_bytes(&write_gguf(&meta, &[]).unwrap()).unwrap();
    Tokenizer::from_header(&header).unwrap()
}

#[test]
fn regression_tags_on_their_own_lines_add_no_blank_lines() {
    let tok = tokenizer(TAG_LINES, &[]);
    let one = conversation(&[("user", "Name three things ... matters.")]);
    let expected = "<|user|>\nName three things ... matters.</s>\n<|assistant|>\n";
    assert_eq!(render_prompt(tok.model_chat_template(), &one), expected);

    // The OpenAI route takes the same template value.
    let request = r#"{"messages":[{"role":"user","content":"Name three things ... matters."}]}"#;
    let plan = ChatRequest::from_json(request).unwrap().plan(tok.model_chat_template()).unwrap();
    assert_eq!(plan.prompt, expected);

    let three = conversation(&[("user", "hi"), ("assistant", "yo"), ("user", "more")]);
    assert_eq!(
        render_prompt(tok.model_chat_template(), &three),
        "<|user|>\nhi</s>\n<|assistant|>\nyo</s>\n<|user|>\nmore</s>\n<|assistant|>\n"
    );
}

#[test]
fn templates_that_need_no_trimming_render_as_jinja2_does() {
    let talk = conversation(&[("user", "hi"), ("assistant", "yo"), ("user", "more")]);
    let system = conversation(&[("system", "be brief"), ("user", "hi")]);
    let cases = [
        (
            template(ONE_LINE, "<|im_start|>", "<|im_end|>", false),
            "<|im_start|>system\nAnswer in one line.<|im_end|>\n\
             <|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nyo<|im_end|>\n<|im_start|>user\nmore<|im_end|>\n\
             <|im_start|>assistant\n",
            "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
        ),
        (
            template(TRIMMED, "<bos>", "<eos>", true),
            "[user] hi\n[assistant] yo\n[user] more\n[assistant] ",
            "[system] be brief\n[user] hi\n[assistant] ",
        ),
        (
            template(BOS_FIRST, "<s>", "<|endoftext|>", true),
            "<|user|>\nhi<|end|>\n<|assistant|>\nyo<|end|>\n<|user|>\nmore<|end|>\n<|assistant|>\n",
            "<|system|>\nbe brief<|end|>\n<|user|>\nhi<|end|>\n<|assistant|>\n",
        ),
        (
            template(BONSAI, "", "<|im_end|>", false),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nyo<|im_end|>\n<|im_start|>user\nmore<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n",
            "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        ),
    ];
    for (model, expected_talk, expected_system) in cases {
        assert_eq!(apply_chat_template(model, &talk, true).unwrap(), expected_talk);
        assert_eq!(apply_chat_template(model, &system, true).unwrap(), expected_system);
        // The template's text alone, with no BOS or EOS to give, renders the same.
        assert_eq!(apply_chat_template(model.source, &talk, true).unwrap(), expected_talk);
    }
    let refused = apply_chat_template(TRIMMED, &conversation(&[("critic", "x")]), true).unwrap_err();
    assert!(format!("{refused:#}").contains("no such role: critic"), "{refused:#}");
}

#[test]
fn regression_block_whitespace_is_trimmed_as_jinja2_does() {
    let shapes = [
        ("a\n  {% if x %}\n  b\n  {% endif %}\nc\n", "a\n  b\nc"),
        ("a\n  {%- if x %}\n  b\n  {%- endif %}\nc\n\n", "a  bc\n"),
        ("a\n  {% if x -%}\n  b\n  {% endif -%}\n  c", "a\nb\nc"),
        ("a\n  {%+ if x +%}\n  b\n  {%+ endif +%}\nc", "a\n  \n  b\n  \nc"),
        ("  {# note #}\nd {# x #} e\n\t{#- y -#}\n f", "d  ef"),
        ("  {{ x }}\n  {{- x }}\n  {{ x -}}\n z\n", "  11\n  1z"),
        ("{% if x %} {% endif %}  {% if x %}q{% endif %}\n\n", "   q"),
        ("  {% set y = 1 %}  {{ y }}\n{% for i in [1,2] %}\n{{ i }}\n{% endfor %}\n", "  1\n1\n2\n"),
    ];
    for (source, expected) in shapes {
        // `x` stands for a variable a chat template has.
        let source = source.replace('x', "eos_token");
        assert_eq!(apply_chat_template(template(&source, "", "1", false), &[], false).unwrap(), expected, "{source:?}");
    }
}

#[test]
fn regression_one_bos_reaches_the_model_when_the_model_or_its_template_asks_for_one() {
    let emits = "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}";
    let silent = "{% for m in messages %}{{ m.content }}{% endfor %}";
    let add_bos = |on| [("tokenizer.ggml.add_bos_token", MetaValue::Bool(on))];
    let hi = conversation(&[("user", "hi")]);
    // Neither asks: no BOS, as in llama.cpp.
    for (source, on, bos) in [(emits, true, 1), (emits, false, 1), (silent, true, 1), (silent, false, 0)] {
        let tok = tokenizer(source, &add_bos(on));
        let ids = tok.encode(&render_prompt(tok.model_chat_template(), &hi), true).unwrap();
        assert_eq!(ids.iter().filter(|&&id| id == BOS).count(), bos, "{source} add_bos={on}: {ids:?}");
        assert_eq!(ids.first() == Some(&BOS), bos == 1, "{source} add_bos={on}: {ids:?}");
    }
}

/// The template is made up, in the Llama 2 shape: a BOS and an EOS around every exchange.
#[test]
fn regression_only_the_edge_tokens_the_tokenizer_adds_are_dropped() {
    let source = "{% for m in messages %}{{ bos_token }}{{ m.content }}{{ eos_token }}{% endfor %}";
    let msgs = conversation(&[("user", "a"), ("user", "b")]);
    let render = |add_bos, add_eos| {
        let model = ChatTemplate { add_eos, ..template(source, "<s>", "</s>", add_bos) };
        apply_chat_template(model, &msgs, true).unwrap()
    };
    assert_eq!(render(false, false), "<s>a</s><s>b</s>");
    assert_eq!(render(true, false), "a</s><s>b</s>");
    assert_eq!(render(true, true), "a</s><s>b");
}

#[test]
fn regression_a_model_without_the_token_gives_the_template_an_empty_one() {
    let absent = MetaValue::U32(u32::MAX);
    let tok = tokenizer(
        "[{{ bos_token }}|{{ eos_token }}]",
        &[("tokenizer.ggml.eos_token_id", absent.clone()), ("tokenizer.ggml.bos_token_id", absent)],
    );
    assert_eq!(render_prompt(tok.model_chat_template(), &[]), "[|]");
    assert_eq!(Tokenizer::from_parts(vec!["a".into()], vec![]).model_chat_template(), ChatTemplate::default());
}

#[test]
fn regression_a_failing_template_gives_a_warning_and_no_template_does_not() {
    // regression: it was written to stderr, which a browser does not have.
    let msgs = conversation(&[("user", "hi")]);
    let warning = |source: &str| chat_prompt(source, &msgs).unwrap().warning;
    let failing = "<|im_start|>{{ messages.nope() }}";
    let given = chat_prompt(failing, &msgs).unwrap();
    assert_eq!(given.text, chatml_prompt(&msgs));
    let why = given.warning.unwrap();
    assert!(why.contains("ChatML") && why.contains("nope"), "{why}");
    assert!(warning("{{ broken( }}").unwrap().contains("`role: content` lines"));
    assert_eq!((warning(" \n"), warning("ok")), (None, None));

    let request = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let plan = ChatRequest::from_json(request).unwrap().plan(failing).unwrap();
    assert_eq!((plan.prompt, plan.template_warning), (given.text, Some(why)));
}

#[test]
fn regression_a_conversation_the_template_refuses_is_a_typed_error_with_its_reason() {
    // regression: the model got the conversation in another format instead, with a warning.
    // A role that folding leaves as it is.
    let msgs = conversation(&[("critic", "hi")]);
    let in_macro = "{% macro m() %}{{ raise_exception('no such role: critic') }}{% endmacro %}{{ m() }}";
    for source in [TRIMMED, in_macro] {
        let refused = chat_prompt(source, &msgs).unwrap_err();
        assert!(matches!(&refused, PromptError::Refused(why) if why == "no such role: critic"), "{source}: {refused}");
        let request = r#"{"messages":[{"role":"critic","content":"hi"}]}"#;
        let planned = ChatRequest::from_json(request).unwrap().plan(source).unwrap_err();
        assert_eq!(planned, refused.to_string());
        assert!(planned.starts_with("prompt_refused: ") && planned.ends_with(": no such role: critic"), "{planned}");
    }
    assert!(chat_prompt(TRIMMED, &conversation(&[("user", "hi")])).is_ok());
}

#[test]
fn regression_a_warning_is_reported_once() {
    // regression: one failing template wrote a line at every request.
    let (mut once, mut lines) = (OnceReport::default(), Vec::new());
    for warning in [None, Some("a"), None, Some("a"), Some("b")] {
        once.report(warning.map(String::from), |line| lines.push(line.to_string()));
    }
    assert_eq!(lines, ["a"]);
}
