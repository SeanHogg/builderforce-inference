//! OpenAI `response_format` / llama.cpp `grammar`: parsed, then applied as sampling
//! constraints.

use bfi_runtime::SampleParams;
use serde_json::Value;

/// OpenAI `response_format` / llama.cpp `grammar` after parse.
/// The sampler constrains tokens to it (`bfi_runtime::sample::constraint::apply_constraint`,
/// called from the engine's logit mask) for a subset: a token-id union grammar
/// (`root ::= id(N) | …`), a single-literal grammar (`root ::= "…"`), and a JSON object
/// (a brace/string prefix scan). `json_schema` is constrained as a JSON object — the schema
/// itself is not validated — and any other grammar decodes unconstrained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputConstraint {
    Free,
    JsonObject,
    JsonSchema,
    Grammar,
}

pub(super) fn parse_output_constraint(
    response_format: Option<&Value>,
    grammar: Option<&str>,
) -> Result<OutputConstraint, String> {
    let grammar = grammar.map(str::trim).filter(|s| !s.is_empty());
    let format = match response_format {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_response_format(v)?),
    };
    if grammar.is_some() {
        return Ok(OutputConstraint::Grammar);
    }
    Ok(format.unwrap_or(OutputConstraint::Free))
}

fn parse_response_format(v: &Value) -> Result<OutputConstraint, String> {
    match v {
        Value::String(s) => match s.as_str() {
            "text" => Ok(OutputConstraint::Free),
            "json" | "json_object" => Ok(OutputConstraint::JsonObject),
            other => Err(format!(
                "unsupported response_format '{other}'; expected text, json_object, or json_schema"
            )),
        },
        Value::Object(obj) => {
            let ty = obj
                .get("type")
                .and_then(Value::as_str)
                .ok_or_else(|| "response_format.type is required".to_string())?;
            match ty {
                "text" => Ok(OutputConstraint::Free),
                "json" | "json_object" => Ok(OutputConstraint::JsonObject),
                "json_schema" => {
                    let schema = obj.get("json_schema").ok_or_else(|| {
                        "response_format.json_schema is required when type is json_schema"
                            .to_string()
                    })?;
                    if schema.is_null() {
                        return Err(
                            "response_format.json_schema is required when type is json_schema"
                                .into(),
                        );
                    }
                    Ok(OutputConstraint::JsonSchema)
                }
                other => Err(format!(
                    "unsupported response_format.type '{other}'; expected text, json_object, or json_schema"
                )),
            }
        }
        _ => Err("response_format must be an object".to_string()),
    }
}

pub(super) fn apply_output_constraint(
    params: &mut SampleParams,
    c: OutputConstraint,
    grammar: Option<&str>,
) {
    match c {
        OutputConstraint::Free => {}
        OutputConstraint::JsonObject | OutputConstraint::JsonSchema => {
            params.json_object = true;
        }
        OutputConstraint::Grammar => {
            params.grammar = grammar
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn apply_constraint_json_object_sets_flag() {
        let mut p = SampleParams::default();
        apply_output_constraint(&mut p, OutputConstraint::JsonObject, None);
        assert!(p.json_object);
        assert!(p.grammar.is_none());
    }

    #[test]
    fn apply_constraint_grammar_copies_string() {
        let mut p = SampleParams::default();
        apply_output_constraint(&mut p, OutputConstraint::Grammar, Some("root ::= \"a\""));
        assert_eq!(p.grammar.as_deref(), Some("root ::= \"a\""));
        assert!(!p.json_object);
    }

    #[test]
    fn output_constraint_honors_json_modes_and_grammar() {
        assert_eq!(
            parse_output_constraint(None, None).unwrap(),
            OutputConstraint::Free
        );
        assert_eq!(
            parse_output_constraint(Some(&json!({"type": "text"})), None).unwrap(),
            OutputConstraint::Free
        );
        assert_eq!(
            parse_output_constraint(Some(&json!({"type": "json_object"})), None).unwrap(),
            OutputConstraint::JsonObject
        );
        assert_eq!(
            parse_output_constraint(Some(&json!("json")), None).unwrap(),
            OutputConstraint::JsonObject
        );
        assert_eq!(
            parse_output_constraint(
                Some(&json!({
                    "type": "json_schema",
                    "json_schema": {"name": "out", "schema": {"type": "object"}}
                })),
                None
            )
            .unwrap(),
            OutputConstraint::JsonSchema
        );
        assert_eq!(
            parse_output_constraint(None, Some("root ::= object")).unwrap(),
            OutputConstraint::Grammar
        );
        assert_eq!(
            parse_output_constraint(Some(&json!({"type": "json_object"})), Some("  ")).unwrap(),
            OutputConstraint::JsonObject
        );
    }

    #[test]
    fn output_constraint_rejects_unknown_and_incomplete() {
        let err = parse_output_constraint(Some(&json!({"type": "xml"})), None).unwrap_err();
        assert!(err.contains("xml"), "{err}");
        let err = parse_output_constraint(Some(&json!({"type": "json_schema"})), None).unwrap_err();
        assert!(err.contains("json_schema"), "{err}");
        let err = parse_output_constraint(Some(&json!(1)), None).unwrap_err();
        assert!(err.contains("object"), "{err}");
    }
}
