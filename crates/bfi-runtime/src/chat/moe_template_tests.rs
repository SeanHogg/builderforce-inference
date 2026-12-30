//! The chat templates of the DeepSeek and GLM mixture-of-experts models: plain talk, and a
//! call with its result. The expected text is Jinja2 3.1.6's with transformers' settings, but
//! for the order of the keys of a map: they are sorted here, so Jinja2 was given them sorted.
//! With the keys as a client sends them, its `<tools>` lines and arguments keep that order.
//!
//! The templates of DeepSeek V3.1 and GLM are parts of the ones in published GGUF files, read
//! 2026-12-30: third-party text, whose notices are in THIRD_PARTY_NOTICES. What is left out
//! are instructions and branches no test here takes; the whole templates render the rest of
//! these conversations the same.

use super::*;
use crate::openai::ChatRequest;

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";

/// The prompt format of DeepSeek V2, V2 Lite and Coder V2. Written for this test: the models'
/// own template is under DeepSeek's model licence. Both render these conversations the same.
const DEEPSEEK_V2: &str = r##"{{ bos_token }}
{%- for m in messages %}
{%- if m.role == 'system' %}{{ m.content ~ '\n\n' }}
{%- elif m.role == 'user' %}{{ 'User: ' ~ m.content ~ '\n\n' }}
{%- elif m.role == 'assistant' %}{{ 'Assistant: ' ~ m.content ~ eos_token }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}"##;

/// DeepSeek V3.1: the call's arguments are text that is joined to the rest.
const DEEPSEEK_V31: &str = r##"{% if not thinking is defined %}{% set thinking = false %}{% endif %}{% set ns = namespace(is_first=false, is_tool=false, system_prompt='', is_last_user=false) %}{%- for message in messages %}{%- if message['role'] == 'system' %}{% set ns.system_prompt = ns.system_prompt + message['content'] %}{%- endif %}{%- endfor %}{{ bos_token }}{{ ns.system_prompt }}{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.is_tool = false -%}{%- set ns.is_first = false -%}{%- set ns.is_last_user = true -%}{{'<｜User｜>' + message['content']}}{%- endif %}{%- if message['role'] == 'assistant' and message['tool_calls'] is defined and message['tool_calls'] is not none %}{%- if ns.is_last_user %}{{'<｜Assistant｜></think>'}}{%- endif %}{%- set ns.is_last_user = false -%}{%- set ns.is_first = false %}{%- set ns.is_tool = false -%}{%- for tool in message['tool_calls'] %}{%- if not ns.is_first %}{{message['content'] + '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' + tool['function']['name'] + '<｜tool▁sep｜>' + tool['function']['arguments'] + '<｜tool▁call▁end｜>'}}{%- set ns.is_first = true -%}{%- else %}{{'<｜tool▁call▁begin｜>'+ tool['function']['name'] + '<｜tool▁sep｜>' + tool['function']['arguments'] + '<｜tool▁call▁end｜>'}}{%- endif %}{%- endfor %}{{'<｜tool▁calls▁end｜><｜end▁of▁sentence｜>'}}{%- endif %}{%- if message['role'] == 'assistant' and (message['tool_calls'] is not defined or message['tool_calls'] is none) %}{%- if ns.is_last_user %}{{'<｜Assistant｜>'}}{{'</think>'}}{%- endif %}{%- set ns.is_last_user = false -%}{%- set content = message['content'] -%}{%- if '</think>' in content %}{%- set content = content.split('</think>', 1)[1] -%}{%- endif %}{{content + '<｜end▁of▁sentence｜>'}}{%- endif %}{%- if message['role'] == 'tool' %}{%- set ns.is_last_user = false -%}{%- set ns.is_tool = true -%}{{'<｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- endif %}{%- endfor -%}{%- if add_generation_prompt and ns.is_last_user and not ns.is_tool %}{{'<｜Assistant｜>'}}{%- if not thinking %}{{'</think>'}}{%- else %}{{'<think>'}}{%- endif %}{% endif %}"##;

/// GLM 4.5, 4.5 Air and 4.6, and the same way in 4.7: arguments that are not a map are left out.
const GLM_45: &str = r##"[gMASK]<sop>
{%- if tools -%}
<|system|>
# Tools

<tools>
{% for tool in tools %}
{{ tool | tojson(ensure_ascii=False) }}
{% endfor %}
</tools>
{%- endif -%}
{%- macro visible_text(content) -%}
    {%- if content is string -%}
        {{- content }}
    {%- endif -%}
{%- endmacro -%}
{%- set ns = namespace(last_user_index=-1) %}
{%- for m in messages %}
    {%- if m.role == 'user' %}
        {% set ns.last_user_index = loop.index0 -%}
    {%- endif %}
{%- endfor %}
{% for m in messages %}
{%- if m.role == 'user' -%}<|user|>
{{ visible_text(m.content) }}
{{- '/nothink' if (enable_thinking is defined and not enable_thinking and not visible_text(m.content).endswith("/nothink")) else '' -}}
{%- elif m.role == 'assistant' -%}
<|assistant|>
{%- set reasoning_content = '' %}
{%- set content = visible_text(m.content) %}
{%- if '</think>' in content %}
    {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
    {%- set content = content.split('</think>')[-1].lstrip('\n') %}
{%- endif %}
{%- if loop.index0 > ns.last_user_index and reasoning_content -%}
{{ '\n<think>' + reasoning_content.strip() +  '</think>'}}
{%- else -%}
{{ '\n<think></think>' }}
{%- endif -%}
{%- if content.strip() -%}
{{ '\n' + content.strip() }}
{%- endif -%}
{% if m.tool_calls %}
{% for tc in m.tool_calls %}
{%- if tc.function %}
    {%- set tc = tc.function %}
{%- endif %}
{{ '\n<tool_call>' + tc.name }}
{% set _args = tc.arguments %}{% if _args is mapping %}
{% for k, v in _args|items %}
<arg_key>{{ k }}</arg_key>
<arg_value>{{ v | tojson(ensure_ascii=False) if v is not string else v }}</arg_value>
{% endfor %}{%- endif %}
</tool_call>{% endfor %}
{% endif %}
{%- elif m.role == 'tool' -%}
{%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
    {{- '<|observation|>' }}
{%- endif %}
{{- '\n<tool_response>\n' }}
{{- m.content }}
{{- '\n</tool_response>' }}
{%- elif m.role == 'system' -%}
<|system|>
{{ visible_text(m.content) }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    <|assistant|>{{- '\n<think></think>' if (enable_thinking is defined and not enable_thinking) else '' -}}
{%- endif -%}"##;

/// GLM 4.7 Flash: arguments that are not a map are an error.
const GLM_47: &str = r##"[gMASK]<sop>
{%- if tools -%}
<|system|>
# Tools

<tools>
{% for tool in tools %}
{{ tool | tojson(ensure_ascii=False) }}
{% endfor %}
</tools>
{%- endif -%}
{% for m in messages %}
{%- if m.role == 'user' -%}<|user|>{{ m.content }}
{%- elif m.role == 'assistant' -%}
<|assistant|>
{%- set content = m.content %}
{%- if '</think>' in content %}
    {%- set content = content.split('</think>')[-1].lstrip('\n') %}
{%- endif %}
{{- '</think>' -}}
{%- if content.strip() -%}
{{ content.strip() }}
{%- endif -%}
{% if m.tool_calls %}
{% for tc in m.tool_calls %}
{%- if tc.function %}
    {%- set tc = tc.function %}
{%- endif %}
{{- '<tool_call>' + tc.name -}}
{% set _args = tc.arguments %}{% for k, v in _args.items() %}<arg_key>{{ k }}</arg_key><arg_value>{{ v | tojson(ensure_ascii=False) if v is not string else v }}</arg_value>{% endfor %}</tool_call>{% endfor %}
{% endif %}
{%- elif m.role == 'tool' -%}
{%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
    {{- '<|observation|>' }}
{%- endif %}
{{- '<tool_response>' }}
{{- m.content }}
{{- '</tool_response>' }}
{%- elif m.role == 'system' -%}
<|system|>{{ m.content }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    <|assistant|>{{- '</think>' if (enable_thinking is defined and not enable_thinking) else '<think>' -}}
{%- endif -%}"##;

/// `source` for a model whose tokenizer adds the BOS or not. GLM's templates use neither
/// token, and its files say nothing of adding one.
fn model(source: &str, add_bos: bool) -> ChatTemplate<'_> {
    ChatTemplate { source, bos: BOS, eos: EOS, add_bos, add_eos: false }
}

/// The prompt of a request that must not need the built-in format.
fn prompt(source: &str, add_bos: bool, request: &str) -> String {
    let plan = ChatRequest::from_json(request).unwrap().plan(model(source, add_bos)).unwrap();
    assert_eq!((plan.template_warning, plan.folded), (None, false));
    plan.prompt
}

const PLAIN: &str = r#"{"messages":[
    {"role":"user","content":"hi"},
    {"role":"assistant","content":"<think>a</think>yo"},
    {"role":"user","content":"more"}
]}"#;

/// The arguments are JSON text, as clients send them.
const TOOLS: &str = r#"{"messages":[
    {"role":"system","content":"be brief"},
    {"role":"user","content":"read it"},
    {"role":"assistant","content":"","tool_calls":[
        {"id":"c1","type":"function","function":{"name":"read","arguments":"{\"lines\":[1,2],\"path\":\"a b.rs\"}"}}
    ]},
    {"role":"tool","tool_call_id":"c1","content":"fn main() {}"}
],"tools":[
    {"type":"function","function":{"name":"read","description":"Don't <read> é","parameters":{"type":"object"}}}
]}"#;

#[test]
fn plain_talk_renders_as_jinja2_does() {
    let cases = [
        (
            DEEPSEEK_V2,
            "<｜begin▁of▁sentence｜>User: hi\n\nAssistant: <think>a</think>yo<｜end▁of▁sentence｜>User: more\n\nAssistant:",
        ),
        (
            DEEPSEEK_V31,
            "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>yo<｜end▁of▁sentence｜><｜User｜>more<｜Assistant｜></think>",
        ),
        (GLM_45, "[gMASK]<sop><|user|>\nhi<|assistant|>\n<think></think>\nyo<|user|>\nmore<|assistant|>"),
        (GLM_47, "[gMASK]<sop><|user|>hi<|assistant|></think>yo<|user|>more<|assistant|><think>"),
    ];
    for (source, expected) in cases {
        assert_eq!(prompt(source, false, PLAIN), expected);
    }
}

#[test]
fn deepseek_calls_keep_the_arguments_as_the_client_wrote_them() {
    // The template of V2 has no calls.
    assert_eq!(
        prompt(DEEPSEEK_V2, false, TOOLS),
        "<｜begin▁of▁sentence｜>be brief\n\nUser: read it\n\nAssistant: <｜end▁of▁sentence｜>Assistant:"
    );
    assert_eq!(
        prompt(DEEPSEEK_V31, false, TOOLS),
        "<｜begin▁of▁sentence｜>be brief<｜User｜>read it<｜Assistant｜></think>\
         <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>read<｜tool▁sep｜>{\"lines\":[1,2],\"path\":\"a b.rs\"}<｜tool▁call▁end｜>\
         <｜tool▁calls▁end｜><｜end▁of▁sentence｜><｜tool▁output▁begin｜>fn main() {}<｜tool▁output▁end｜>"
    );
}

#[test]
fn regression_glm_calls_keep_their_arguments() {
    // regression: `tojson(ensure_ascii=False)` was an error, so a request with tools got
    // `role: content` lines. Past that, arguments as text were left out by GLM 4.5's template
    // and were an error in 4.7 Flash's.
    assert_eq!(
        prompt(GLM_45, false, TOOLS),
        "[gMASK]<sop><|system|>\n# Tools\n\n<tools>\n\
         {\"function\": {\"description\": \"Don't <read> é\", \"name\": \"read\", \"parameters\": {\"type\": \"object\"}}, \"type\": \"function\"}\n\
         </tools><|system|>\nbe brief<|user|>\nread it<|assistant|>\n<think></think>\n\
         <tool_call>read\n<arg_key>lines</arg_key>\n<arg_value>[1, 2]</arg_value>\n<arg_key>path</arg_key>\n<arg_value>a b.rs</arg_value>\n</tool_call>\
         <|observation|>\n<tool_response>\nfn main() {}\n</tool_response><|assistant|>"
    );
    assert_eq!(
        prompt(GLM_47, false, TOOLS),
        "[gMASK]<sop><|system|>\n# Tools\n\n<tools>\n\
         {\"function\": {\"description\": \"Don't <read> é\", \"name\": \"read\", \"parameters\": {\"type\": \"object\"}}, \"type\": \"function\"}\n\
         </tools><|system|>be brief<|user|>read it<|assistant|></think>\
         <tool_call>read<arg_key>lines</arg_key><arg_value>[1, 2]</arg_value><arg_key>path</arg_key><arg_value>a b.rs</arg_value></tool_call>\
         <|observation|><tool_response>fn main() {}</tool_response><|assistant|><think>"
    );
}

#[test]
fn regression_a_glm_call_without_arguments_keeps_the_model_s_format() {
    // regression: 4.7 Flash's template failed on blank text and on null, and the whole chat
    // fell back to the built-in format.
    let given = r#""arguments":"{\"lines\":[1,2],\"path\":\"a b.rs\"}""#;
    assert!(TOOLS.contains(given));
    for nothing in [r#""arguments":"""#, r#""arguments":" ""#, r#""arguments":null"#, r#""arguments":"{}""#] {
        let request = TOOLS.replace(given, nothing);
        let (glm_45, glm_47) = (prompt(GLM_45, false, &request), prompt(GLM_47, false, &request));
        assert!(glm_45.contains("\n<tool_call>read\n</tool_call><|observation|>"), "{nothing}: {glm_45}");
        assert!(glm_47.contains("</think><tool_call>read</tool_call><|observation|>"), "{nothing}: {glm_47}");
    }
}

#[test]
fn a_bos_the_tokenizer_adds_is_not_in_the_prompt_too() {
    for source in [DEEPSEEK_V2, DEEPSEEK_V31] {
        let (own, added) = (prompt(source, false, PLAIN), prompt(source, true, PLAIN));
        assert_eq!(own, format!("{BOS}{added}"));
        assert!(!added.contains(BOS), "{added}");
    }
}

#[test]
fn regression_deepseek_drops_only_the_first_thinking_of_a_turn() {
    // regression: `split` cut at every `</think>`, and the text after the second one was lost.
    let talk = [
        ChatMessage { role: "user".into(), content: "hi".into() },
        ChatMessage { role: "assistant".into(), content: "a</think>b</think>c".into() },
    ];
    assert_eq!(
        apply_chat_template(model(DEEPSEEK_V31, true), &talk, false).unwrap(),
        "<｜User｜>hi<｜Assistant｜></think>b</think>c<｜end▁of▁sentence｜>"
    );
}
