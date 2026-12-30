//! OpenAI / Anthropic tool specs, `tool_choice`, and parse-from-decode.
//!
//! Constrained decode for `required` / named choice lives in [`crate::sample`].
//! This module is the request/response seam: parse schemas, emit tool-call JSON.

use serde_json::{json, Value};

use crate::chat::ChatMessage;
use crate::sample::SampleParams;

mod cursor;
mod markup;
#[cfg(test)]
mod markup_tests;
mod offered;
mod parse;
mod watch;
#[cfg(test)]
mod watch_tests;

#[cfg(test)]
pub(crate) use markup::TOOL_CALL_OPEN;
pub(crate) use markup::{first_opening, openings};
pub use offered::OfferedTools;
pub use parse::parse_tool_calls;
pub(crate) use parse::FENCE;
pub(crate) use watch::ToolCallWatch;

/// One function the model may call.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// OpenAI `tool_choice` / Anthropic equivalent.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ToolChoice {
    /// Do not call tools; emit plain text.
    #[default]
    None,
    /// Model may call a tool or answer in text.
    Auto,
    /// Decode is constrained to a JSON tool-call object.
    Required,
    /// Decode is constrained to a JSON call of this function.
    Named(String),
}

impl ToolChoice {
    /// `required` and named choices mask logits (JSON object / name prefix).
    pub fn constrains(&self) -> bool {
        matches!(self, Self::Required | Self::Named(_))
    }
}

/// One parsed tool call from model text (OpenAI `tool_calls[]` row).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl ParsedToolCall {
    pub fn openai_json(&self) -> Value {
        json!({
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            }
        })
    }

    pub fn anthropic_json(&self) -> Value {
        let input = serde_json::from_str::<Value>(&self.arguments).unwrap_or(json!({}));
        json!({
            "type": "tool_use",
            "id": self.id,
            "name": self.name,
            "input": input,
        })
    }
}

/// Parse OpenAI `{type,function:{name,...}}` or Anthropic `{name,input_schema}` tools.
pub fn parse_tool_specs(v: &Value) -> Result<Vec<ToolSpec>, String> {
    let arr: Vec<Value> = match v {
        Value::Null => return Ok(vec![]),
        Value::Array(a) => a.clone(),
        Value::Object(_) => vec![v.clone()],
        _ => return Err("tools must be an array".into()),
    };
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        out.push(spec_from_value(item).map_err(|e| format!("tools[{i}]: {e}"))?);
    }
    Ok(out)
}

fn spec_from_value(v: &Value) -> Result<ToolSpec, String> {
    let obj = v.as_object().ok_or_else(|| "tool must be an object".to_string())?;
    if let Some(func) = obj.get("function") {
        let name = func
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if name.is_empty() {
            return Err("function.name is required".into());
        }
        return Ok(ToolSpec {
            name: name.into(),
            description: func
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .into(),
            parameters: func.get("parameters").cloned().unwrap_or(json!({})),
        });
    }
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if name.is_empty() {
        return Err("name is required".into());
    }
    Ok(ToolSpec {
        name: name.into(),
        description: obj
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .into(),
        parameters: obj
            .get("input_schema")
            .or_else(|| obj.get("parameters"))
            .cloned()
            .unwrap_or(json!({})),
    })
}

/// Parse OpenAI string/object or Anthropic `{type: auto|any|tool|none}` `tool_choice`.
pub fn parse_tool_choice(v: Option<&Value>) -> Result<ToolChoice, String> {
    let Some(v) = v else {
        return Ok(ToolChoice::None);
    };
    match v {
        Value::Null => Ok(ToolChoice::None),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(ToolChoice::None),
            "auto" => Ok(ToolChoice::Auto),
            "required" | "any" => Ok(ToolChoice::Required),
            other => Err(format!(
                "unsupported tool_choice '{other}'; expected none, auto, or required"
            )),
        },
        Value::Object(obj) => {
            let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
            match ty {
                "none" => Ok(ToolChoice::None),
                "auto" => Ok(ToolChoice::Auto),
                "required" | "any" => Ok(ToolChoice::Required),
                "function" => named_from_function(obj),
                "tool" => {
                    let name = obj.get("name").and_then(Value::as_str).unwrap_or("").trim();
                    if name.is_empty() {
                        return Err("tool_choice.name is required".into());
                    }
                    Ok(ToolChoice::Named(name.into()))
                }
                "" => {
                    if obj.get("function").is_some() {
                        named_from_function(obj)
                    } else {
                        Err("tool_choice.type is required".into())
                    }
                }
                other => Err(format!("unsupported tool_choice.type '{other}'")),
            }
        }
        _ => Err("tool_choice must be a string or object".into()),
    }
}

fn named_from_function(obj: &serde_json::Map<String, Value>) -> Result<ToolChoice, String> {
    let name = obj
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if name.is_empty() {
        return Err("tool_choice.function.name is required".into());
    }
    Ok(ToolChoice::Named(name.into()))
}

/// System preamble listing tools so the chat template / naive prompt can see them.
pub fn tools_system_block(tools: &[ToolSpec], choice: &ToolChoice) -> Option<String> {
    if tools.is_empty() || matches!(choice, ToolChoice::None) {
        return None;
    }
    let mut s = String::from(
        "You may call tools by emitting a JSON object {\"name\":...,\"arguments\":...}.\nTools:\n",
    );
    for t in tools {
        s.push_str(&format!(
            "- {}: {}\n  parameters: {}\n",
            t.name, t.description, t.parameters
        ));
    }
    match choice {
        ToolChoice::Required => s.push_str("You must call one of these tools.\n"),
        ToolChoice::Named(n) => s.push_str(&format!("You must call the tool `{n}`.\n")),
        _ => {}
    }
    Some(s)
}

/// Apply a request's `tools` / `tool_choice` to `params`. Returns the parsed
/// tools and whether tool calling is on. A `required` or named choice also
/// constrains decode to a JSON object.
pub fn apply_tools(
    params: &mut SampleParams,
    tools_val: Option<&Value>,
    choice_val: Option<&Value>,
) -> Result<(Vec<ToolSpec>, bool), String> {
    let tools: Vec<ToolSpec> = match tools_val {
        None | Some(Value::Null) => vec![],
        Some(v) => parse_tool_specs(v)?,
    };
    let mut choice = parse_tool_choice(choice_val)?;
    if !tools.is_empty() && choice_val.is_none() {
        choice = ToolChoice::Auto;
    }
    if matches!(choice, ToolChoice::Required) && tools.is_empty() {
        return Err("tool_choice 'required' needs a non-empty tools array".into());
    }
    if let ToolChoice::Named(ref n) = choice {
        if !tools.iter().any(|t| &t.name == n) {
            return Err(format!("tool_choice function '{n}' is not in tools"));
        }
    }
    params.tool_choice = choice;
    params.tool_names = tools.iter().map(|t| t.name.clone()).collect();
    if params.tool_choice.constrains() {
        params.json_object = true;
    }
    Ok((tools, tools_on(params)))
}

/// Whether a reply under `params` may call a tool (and ends once it has).
pub(crate) fn tools_on(params: &SampleParams) -> bool {
    !params.tool_names.is_empty() && !matches!(params.tool_choice, ToolChoice::None)
}

/// Prepend the [`tools_system_block`] as a system message (templates that do
/// not render `tools` themselves).
pub fn prepend_tools_block(messages: &mut Vec<ChatMessage>, tools: &[ToolSpec], choice: &ToolChoice) {
    if let Some(block) = tools_system_block(tools, choice) {
        messages.insert(
            0,
            ChatMessage {
                role: "system".into(),
                content: block,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openai_and_anthropic_specs() {
        let openai = json!([{
            "type": "function",
            "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}
        }]);
        let t = parse_tool_specs(&openai).unwrap();
        assert_eq!(t[0].name, "f");
        assert_eq!(t[0].description, "d");

        let anth = json!([{"name": "g", "input_schema": {"type": "object"}}]);
        let t = parse_tool_specs(&anth).unwrap();
        assert_eq!(t[0].name, "g");
    }

    #[test]
    fn choice_parses_string_and_objects() {
        assert_eq!(
            parse_tool_choice(Some(&json!("auto"))).unwrap(),
            ToolChoice::Auto
        );
        assert_eq!(
            parse_tool_choice(Some(&json!("required"))).unwrap(),
            ToolChoice::Required
        );
        assert_eq!(
            parse_tool_choice(Some(&json!({"type":"function","function":{"name":"f"}}))).unwrap(),
            ToolChoice::Named("f".into())
        );
        assert_eq!(
            parse_tool_choice(Some(&json!({"type":"tool","name":"g"}))).unwrap(),
            ToolChoice::Named("g".into())
        );
        assert_eq!(
            parse_tool_choice(Some(&json!({"type":"any"}))).unwrap(),
            ToolChoice::Required
        );
        assert!(parse_tool_choice(Some(&json!("banana"))).is_err());
    }

    #[test]
    fn parse_json_and_xml_tool_calls() {
        let tools = OfferedTools::default();
        let calls = parse_tool_calls(r#"{"name":"f","arguments":{"q":1}}"#, &tools).unwrap();
        assert_eq!(calls[0].name, "f");
        assert!(calls[0].arguments.contains('1'));
        assert_eq!(calls[0].openai_json()["type"], "function");
        assert_eq!(calls[0].anthropic_json()["type"], "tool_use");

        let xml = parse_tool_calls(
            r#"<tool_call>{"name":"lookup","arguments":{}}</tool_call>"#,
            &tools,
        )
        .unwrap();
        assert_eq!(xml[0].name, "lookup");

        assert!(parse_tool_calls("hello", &tools).is_none());
        assert!(parse_tool_calls(r#"{"foo":1}"#, &tools).is_none());
    }

    #[test]
    fn tools_block_omitted_when_none() {
        let tools = vec![ToolSpec {
            name: "f".into(),
            description: "".into(),
            parameters: json!({}),
        }];
        assert!(tools_system_block(&tools, &ToolChoice::None).is_none());
        assert!(tools_system_block(&tools, &ToolChoice::Required)
            .unwrap()
            .contains("must call"));
    }
}
