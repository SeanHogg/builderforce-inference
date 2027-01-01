//! OpenAI `response_format` / llama.cpp `grammar`: parsed once, then applied as sampling
//! constraints. Every host (`bfi serve`, Node, browser) parses through here, so all of
//! them accept and refuse exactly the same forms.

use serde_json::Value;

use crate::sample::{grammar_supported, SampleParams};

/// Why every host refuses a `json_schema` response format: the schema is never
/// enforced, so accepting it would silently decode any JSON object it asked for none of.
pub const JSON_SCHEMA_UNSUPPORTED: &str =
    "unsupported response_format.type 'json_schema': schemas are not enforced yet";

/// OpenAI `response_format` / llama.cpp `grammar` after parse.
/// The sampler constrains tokens to it ([`crate::apply_constraint`], called from
/// the engine's logit mask) for a subset: a token-id union grammar
/// (`root ::= id(N) | …`), a single-literal grammar (`root ::= "…"`), and a JSON object
/// (a brace/string prefix scan). `json_schema` is refused — the schema would not be
/// enforced — and so is any grammar outside the subset ([`grammar_supported`]), which
/// would decode unconstrained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputConstraint {
    Free,
    JsonObject,
    Grammar,
}

/// Parse the request's `response_format` and `grammar`. A format error is reported
/// before the grammar is looked at.
pub fn parse_output_constraint(
    response_format: Option<&Value>,
    grammar: Option<&str>,
) -> Result<OutputConstraint, String> {
    let grammar = grammar.map(str::trim).filter(|s| !s.is_empty());
    let format = match response_format {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_response_format(v)?),
    };
    if let Some(g) = grammar {
        if !grammar_supported(g) {
            return Err(format!(
                "unsupported grammar '{g}'; expected a token-id union `root ::= id(N) | ...` or a single literal `root ::= \"literal\"`"
            ));
        }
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
                "unsupported response_format '{other}'; expected text or json_object"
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
                    let missing = || {
                        "response_format.json_schema is required when type is json_schema".to_string()
                    };
                    if obj.get("json_schema").ok_or_else(missing)?.is_null() {
                        return Err(missing());
                    }
                    Err(JSON_SCHEMA_UNSUPPORTED.into())
                }
                other => Err(format!(
                    "unsupported response_format.type '{other}'; expected text or json_object"
                )),
            }
        }
        _ => Err("response_format must be an object".to_string()),
    }
}

/// Apply what [`parse_output_constraint`] parsed to the sampling parameters.
pub fn apply_output_constraint(
    params: &mut SampleParams,
    c: OutputConstraint,
    grammar: Option<&str>,
) {
    match c {
        OutputConstraint::Free => {}
        OutputConstraint::JsonObject => {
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
    fn output_constraint_honors_json_modes_and_supported_grammars() {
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
            parse_output_constraint(None, Some("root ::= id(1) | id(2)")).unwrap(),
            OutputConstraint::Grammar
        );
        assert_eq!(
            parse_output_constraint(None, Some("root ::= \"yes\"")).unwrap(),
            OutputConstraint::Grammar
        );
        assert_eq!(
            parse_output_constraint(Some(&json!({"type": "json_object"})), Some("  ")).unwrap(),
            OutputConstraint::JsonObject
        );
        assert_eq!(
            parse_output_constraint(None, Some("")).unwrap(),
            OutputConstraint::Free
        );
    }

    #[test]
    fn output_constraint_rejects_unknown_and_incomplete() {
        let err = parse_output_constraint(Some(&json!({"type": "xml"})), None).unwrap_err();
        assert!(err.contains("xml"), "{err}");
        let err = parse_output_constraint(Some(&json!({"type": "json_schema"})), None).unwrap_err();
        assert!(err.contains("json_schema is required"), "{err}");
        let err = parse_output_constraint(
            Some(&json!({"type": "json_schema", "json_schema": null})),
            None,
        )
        .unwrap_err();
        assert!(err.contains("json_schema is required"), "{err}");
        let err = parse_output_constraint(Some(&json!({"properties": {}})), None).unwrap_err();
        assert!(err.contains("type is required"), "{err}");
        let err = parse_output_constraint(Some(&json!(1)), None).unwrap_err();
        assert!(err.contains("object"), "{err}");
    }

    #[test]
    fn json_schema_is_refused_even_when_structurally_valid() {
        // regression: the schema was accepted and silently constrained as a JSON object.
        let err = parse_output_constraint(
            Some(&json!({
                "type": "json_schema",
                "json_schema": {"name": "out", "schema": {"type": "object"}}
            })),
            None,
        )
        .unwrap_err();
        assert_eq!(err, JSON_SCHEMA_UNSUPPORTED);
    }

    #[test]
    fn unsupported_grammars_are_refused_before_they_decode_unconstrained() {
        for g in ["root ::= object", "root ::= [a-z]+", "nonsense"] {
            let err = parse_output_constraint(None, Some(g)).unwrap_err();
            assert!(err.contains("unsupported grammar"), "{g}: {err}");
        }
        // An unsupported grammar loses to a format error the request also carries.
        let err = parse_output_constraint(Some(&json!({"type": "xml"})), Some("root ::= object")).unwrap_err();
        assert!(err.contains("xml"), "{err}");
    }
}
