//! [`OfferedTools`]: what the reader of a reply knows of the request's tools.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use super::ToolSpec;

/// Schemas looked at for one parameter. Past that it counts as one of no known type: a
/// request cannot make the walk long or deep with references.
const MOST_SCHEMAS: usize = 256;

/// The names of a request's tools, and of each one the parameters that take no string. The
/// value of any other parameter is text a model wrote as it is, also where it reads as JSON.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OfferedTools(BTreeMap<String, BTreeSet<String>>);

impl OfferedTools {
    pub fn new(tools: &[ToolSpec]) -> Self {
        Self(tools.iter().map(|tool| (tool.name.clone(), never_strings(&tool.parameters))).collect())
    }

    /// Tools of which only the names are known: enough to tell whether a reply calls one.
    pub(crate) fn named(names: &[String]) -> Self {
        Self(names.iter().map(|name| (name.clone(), BTreeSet::new())).collect())
    }

    pub(super) fn has(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    /// Whether `parameter` of the tool `name` may be a string.
    pub(super) fn may_be_string(&self, name: &str, parameter: &str) -> bool {
        !self.0.get(name).is_some_and(|never| never.contains(parameter))
    }
}

/// The properties of `parameters` whose schema allows no string.
fn never_strings(parameters: &Value) -> BTreeSet<String> {
    let properties = parameters.get("properties").and_then(Value::as_object).into_iter().flatten();
    properties
        .filter(|(_, schema)| !Schemas { root: parameters, left: MOST_SCHEMAS, open: Vec::new() }.may_be_string(schema))
        .map(|(name, _)| name.clone())
        .collect()
}

/// A walk over the schemas of one parameter.
struct Schemas<'a> {
    root: &'a Value,
    left: usize,
    /// The references being followed.
    open: Vec<&'a str>,
}

impl<'a> Schemas<'a> {
    /// Whether `schema` allows a string. One that says nothing of a type does.
    fn may_be_string(&mut self, schema: &'a Value) -> bool {
        let Some(schema) = schema.as_object().filter(|_| self.left > 0) else {
            return true;
        };
        self.left -= 1;
        let typed = match schema.get("type") {
            Some(Value::String(name)) => Some(name == "string"),
            Some(Value::Array(names)) => Some(names.iter().any(|name| name == "string")),
            _ => None,
        };
        // A type without strings settles it, whatever stands beside it. One with strings is
        // narrowed only by the values themselves.
        if typed == Some(false) {
            return false;
        }
        if let Some(only) = schema.get("const") {
            return only.is_string();
        }
        if let Some(values) = schema.get("enum").and_then(Value::as_array) {
            return values.iter().any(Value::is_string);
        }
        if typed.is_some() {
            return true;
        }
        if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
            return self.reference_may_be_string(reference);
        }
        let choices = ["oneOf", "anyOf"].iter().find_map(|key| schema.get(*key)?.as_array());
        if let Some(choices) = choices.filter(|_| !schema.contains_key("properties")) {
            return choices.iter().any(|choice| self.may_be_string(choice));
        }
        if ["properties", "additionalProperties", "items", "prefixItems"].iter().any(|key| schema.contains_key(*key)) {
            return false;
        }
        let all = schema.get("allOf").and_then(Value::as_array);
        all.is_none_or(|all| all.iter().all(|part| self.may_be_string(part)))
    }

    /// The same of the schema at `reference`, a place in the tool's parameters. A reference to
    /// itself allows nothing; of one to another place nothing is known.
    fn reference_may_be_string(&mut self, reference: &'a str) -> bool {
        if self.open.contains(&reference) {
            return false;
        }
        let root = self.root;
        let Some(schema) = reference.strip_prefix('#').and_then(|place| root.pointer(place)) else {
            return true;
        };
        self.open.push(reference);
        let may = self.may_be_string(schema);
        self.open.pop();
        may
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn regression_a_parameter_may_be_a_string_unless_its_schema_says_otherwise() {
        let cases = [
            (json!({ "type": "string" }), true),
            (json!({ "type": ["null", "string"] }), true),
            (json!({ "type": ["null", "integer"] }), false),
            (json!({ "type": "integer" }), false),
            (json!({ "type": "object" }), false),
            (json!({ "anyOf": [{ "type": "integer" }, { "type": "string" }] }), true),
            (json!({ "oneOf": [{ "type": "integer" }, { "type": "array" }] }), false),
            (json!({ "allOf": [{ "type": "string" }, { "description": "x" }] }), true),
            (json!({ "allOf": [{ "type": "number" }, { "description": "x" }] }), false),
            (json!({ "enum": [1, "a"] }), true),
            (json!({ "enum": [1, 2] }), false),
            (json!({ "const": "a" }), true),
            (json!({ "const": 1 }), false),
            (json!({ "$ref": "#/$defs/text" }), true),
            (json!({ "$ref": "#/$defs/count" }), false),
            (json!({ "$ref": "#/$defs/loop" }), false),
            (json!({ "$ref": "https://example.com/x" }), true),
            (json!({ "properties": {} }), false),
            (json!({ "items": {} }), false),
            // regression: the choices were read before the type, and an object arrived as text.
            (json!({ "type": "object", "anyOf": [{ "required": ["a"] }, { "required": ["b"] }] }), false),
            (json!({ "type": "object", "oneOf": [{ "required": ["a"] }, { "type": "string" }] }), false),
            (json!({ "type": "string", "anyOf": [{ "type": "integer" }, { "minLength": 1 }] }), true),
            (json!({ "type": "string", "enum": ["a", "b"] }), true),
            (json!({ "type": ["string", "integer"], "enum": [1, 2] }), false),
            (json!({ "type": "integer", "const": 1 }), false),
            (json!({ "type": "object", "$ref": "#/$defs/text" }), false),
            (json!({ "description": "x", "$ref": "#/$defs/count" }), false),
            (json!({ "description": "x" }), true),
            (json!({}), true),
            (json!(true), true),
        ];
        for (schema, expected) in cases {
            let defs = json!({
                "text": { "type": "string" },
                "count": { "type": "integer" },
                "loop": { "anyOf": [{ "$ref": "#/$defs/loop" }, { "type": "null" }] },
            });
            let parameters = json!({ "type": "object", "properties": { "p": schema }, "$defs": defs });
            let tools = OfferedTools::new(&[ToolSpec { name: "f".into(), description: String::new(), parameters }]);
            assert_eq!(tools.may_be_string("f", "p"), expected, "{schema}");
        }
        let named = OfferedTools::named(&["f".to_string()]);
        assert!(named.has("f") && !named.has("g") && named.may_be_string("f", "p"));
    }

    #[test]
    fn references_that_double_at_every_step_end() {
        let step = |i: usize| {
            let next = json!({ "$ref": format!("#/$defs/{}", i + 1) });
            (i.to_string(), json!({ "anyOf": [next, next] }))
        };
        let mut defs: serde_json::Map<String, Value> = (0..60).map(step).collect();
        defs.insert("60".into(), json!({ "type": "integer" }));
        let parameters = json!({ "properties": { "p": { "$ref": "#/$defs/0" } }, "$defs": defs });
        let tools = OfferedTools::new(&[ToolSpec { name: "f".into(), description: String::new(), parameters }]);
        assert!(tools.may_be_string("f", "p"));
    }
}
