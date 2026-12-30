//! Python-method shims for GGUF chat templates.
//!
//! HF chat templates are Jinja2 and call Python `str` / `dict` methods
//! (`content.startswith('<tool_response>')`, `content.split('</think>')`,
//! `tool.items()`), which minijinja does not provide. This is the subset the
//! Qwen2/Qwen3 (and Bonsai), DeepSeek and GLM templates use, plus `raise_exception` and
//! `tojson(ensure_ascii=…)`.

use std::io::{self, Write};

use minijinja::value::{from_args, Kwargs, StringInput, Value, ValueKind};
use minijinja::{filters, AutoEscape, Environment, Error, ErrorKind, State};
use serde_json::ser::{Formatter, PrettyFormatter};

use crate::chat::Room;

/// The most bytes that one byte is escaped to, in HTML (`&quot;`) and in JSON (`\u0000`).
const ESCAPED_BYTES: usize = 6;

/// The most spaces `tojson` indents a level by. Templates use 2 or 4; a model file that asks
/// for more would have the process allocate what it likes.
const WIDEST_INDENT: usize = 16;

/// What a template said through `raise_exception`: the source of the error that ends its render.
#[derive(Debug, thiserror::Error)]
#[error("{why}")]
pub(crate) struct Raised {
    pub(crate) why: String,
    /// The instructions the render had left.
    pub(crate) fuel_left: u64,
}

/// Register the shims on `env`. What `replace` makes, the method and minijinja's filter,
/// comes out of `room`.
pub fn install(env: &mut Environment<'_>, room: Room) {
    let of_filter = room.clone();
    env.add_filter("replace", move |state: &State, s: StringInput<'_>, from: StringInput<'_>, to: StringInput<'_>| {
        // A safe argument has the others escaped, and the replacing is done in that text.
        let escapes = !matches!(state.auto_escape(), AutoEscape::None) && (s.is_safe() || from.is_safe() || to.is_safe());
        let made = if escapes {
            // Charged before the copies are made, at the most they can be.
            of_filter.take(s.as_str().len().saturating_add(to.as_str().len()).saturating_mul(ESCAPED_BYTES))?;
            replaced_len(&s.format(state)?, from.as_str(), &to.format(state)?)
        } else {
            replaced_len(s.as_str(), from.as_str(), to.as_str())
        };
        of_filter.take(made)?;
        filters::replace(state, s, from, to)
    });
    env.add_filter("tojson", tojson);
    env.set_unknown_method_callback(move |_, value, method, args| unknown_method(value, method, args, &room));
    env.add_function("raise_exception", |state: &State, msg: String| -> Result<Value, Error> {
        // A render without fuel has none to hand on.
        let fuel_left = state.fuel_levels().map_or(0, |(_, left)| left);
        Err(Error::new(ErrorKind::InvalidOperation, msg.clone()).with_source(Raised { why: msg, fuel_left }))
    });
}

/// minijinja's `tojson`, and with `ensure_ascii`, which that one refuses, the text of Python's
/// `json.dumps`: a space after `,` and `:`, nothing escaped for HTML, and characters outside
/// ASCII as `\uXXXX` only where `ensure_ascii` is true. `indent` means the same in both.
fn tojson(value: &Value, indent: Option<Value>, args: Kwargs) -> Result<Value, Error> {
    let width = match indent.map_or_else(|| args.get("indent"), |indent| Ok(Some(indent)))? {
        None => None,
        Some(indent) => match bool::try_from(indent.clone()) {
            Ok(on) => on.then_some(2),
            Err(_) => Some(usize::try_from(indent)?),
        },
    };
    if width.is_some_and(|width| width > WIDEST_INDENT) {
        return Err(Error::new(ErrorKind::InvalidOperation, format!("tojson takes an indent of at most {WIDEST_INDENT}")));
    }
    let Some(ensure_ascii) = args.get::<Option<bool>>("ensure_ascii")? else {
        // Always given, `false` for none: without it the filter would read a named one itself.
        return filters::tojson(value, Some(width.map_or(Value::from(false), Value::from)), args);
    };
    args.assert_all_used()?;
    let mut text = match width {
        None => json_text(value, PythonJson)?,
        Some(width) => json_text(value, PrettyFormatter::with_indent(" ".repeat(width).as_bytes()))?,
    };
    if ensure_ascii && !text.is_ascii() {
        text = escape_non_ascii(&text);
    }
    Ok(Value::from(text))
}

fn json_text(value: &Value, formatter: impl Formatter) -> Result<String, Error> {
    let cannot = |e: serde_json::Error| Error::new(ErrorKind::InvalidOperation, "cannot serialize to JSON").with_source(e);
    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, formatter);
    serde::Serialize::serialize(value, &mut serializer).map_err(cannot)?;
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// The separators of Python's `json.dumps` without an indent.
struct PythonJson;

impl Formatter for PythonJson {
    fn begin_array_value<W: ?Sized + Write>(&mut self, out: &mut W, first: bool) -> io::Result<()> {
        let separator = if first { "" } else { ", " };
        out.write_all(separator.as_bytes())
    }

    fn begin_object_key<W: ?Sized + Write>(&mut self, out: &mut W, first: bool) -> io::Result<()> {
        self.begin_array_value(out, first)
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, out: &mut W) -> io::Result<()> {
        out.write_all(b": ")
    }
}

/// JSON text with each UTF-16 unit of a character outside ASCII, which only strings hold, as
/// an escape.
fn escape_non_ascii(json: &str) -> String {
    let mut escaped = String::with_capacity(json.len());
    for c in json.chars() {
        if c.is_ascii() {
            escaped.push(c);
        } else {
            for unit in c.encode_utf16(&mut [0; 2]) {
                escaped.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    escaped
}

fn arg_str(args: &[Value], i: usize) -> Option<String> {
    args.get(i).and_then(|v| v.as_str().map(str::to_string))
}

/// The bytes of `s.replace(from, to)`.
fn replaced_len(s: &str, from: &str, to: &str) -> usize {
    let n = s.matches(from).count();
    (s.len() - n * from.len()).saturating_add(n.saturating_mul(to.len()))
}

fn unknown_method(value: &Value, method: &str, args: &[Value], room: &Room) -> Result<Value, Error> {
    if let Some(s) = value.as_str() {
        return str_method(s, method, args, room);
    }
    if value.kind() == ValueKind::Map {
        return map_method(value, method, args);
    }
    Err(Error::from(ErrorKind::UnknownMethod))
}

fn str_method(s: &str, method: &str, args: &[Value], room: &Room) -> Result<Value, Error> {
    let chars = arg_str(args, 0);
    let strip_set = |c: char| match &chars {
        Some(set) => set.contains(c),
        None => c.is_whitespace(),
    };
    Ok(match method {
        "startswith" => Value::from(arg_str(args, 0).is_some_and(|p| s.starts_with(&p))),
        "endswith" => Value::from(arg_str(args, 0).is_some_and(|p| s.ends_with(&p))),
        "strip" => Value::from(s.trim_matches(strip_set)),
        "lstrip" => Value::from(s.trim_start_matches(strip_set)),
        "rstrip" => Value::from(s.trim_end_matches(strip_set)),
        "lower" => Value::from(s.to_lowercase()),
        "upper" => Value::from(s.to_uppercase()),
        "replace" => match (arg_str(args, 0), arg_str(args, 1)) {
            (Some(a), Some(b)) => {
                room.take(replaced_len(s, &a, &b))?;
                Value::from(s.replace(&a, &b))
            }
            _ => return Err(Error::from(ErrorKind::MissingArgument)),
        },
        "split" => split(s, args)?,
        _ => return Err(Error::from(ErrorKind::UnknownMethod)),
    })
}

/// `s.split(sep=None, maxsplit=-1)`: at most `maxsplit` cuts, from the left, and as in Python a
/// negative number is no limit.
fn split(s: &str, args: &[Value]) -> Result<Value, Error> {
    let (sep, most, named): (Option<Value>, Option<Value>, Kwargs) = from_args(args)?;
    let sep = sep.map_or_else(|| named.get("sep"), |sep| Ok(Some(sep)))?;
    let most = most.map_or_else(|| named.get("maxsplit"), |most| Ok(Some(most)))?;
    named.assert_all_used()?;
    let cuts = most.and_then(|most: Value| most.as_usize()).unwrap_or(usize::MAX);
    let parts: Vec<Value> = match sep.as_ref().and_then(Value::as_str) {
        Some(sep) if !sep.is_empty() => s.splitn(cuts.saturating_add(1), sep).map(Value::from).collect(),
        _ => words(s, cuts),
    };
    Ok(Value::from(parts))
}

/// The words of `s`: after `cuts` of them, the rest as it is from its next word on.
fn words(s: &str, cuts: usize) -> Vec<Value> {
    let mut words = Vec::new();
    let mut rest = s.trim_start();
    while !rest.is_empty() {
        let cut = if words.len() < cuts { rest.find(char::is_whitespace) } else { None };
        let (word, after) = rest.split_at(cut.unwrap_or(rest.len()));
        words.push(Value::from(word));
        rest = after.trim_start();
    }
    words
}

fn map_method(map: &Value, method: &str, args: &[Value]) -> Result<Value, Error> {
    let keys: Vec<Value> = map.try_iter()?.collect();
    Ok(match method {
        "items" => Value::from(
            keys.into_iter()
                .map(|k| {
                    let v = map.get_item(&k).unwrap_or_default();
                    Value::from(vec![k, v])
                })
                .collect::<Vec<_>>(),
        ),
        "keys" => Value::from(keys),
        "values" => Value::from(
            keys.iter()
                .map(|k| map.get_item(k).unwrap_or_default())
                .collect::<Vec<_>>(),
        ),
        "get" => {
            let key = args.first().cloned().unwrap_or_default();
            match map.get_item(&key) {
                Ok(v) if !v.is_undefined() => v,
                _ => args.get(1).cloned().unwrap_or(Value::from(())),
            }
        }
        _ => return Err(Error::from(ErrorKind::UnknownMethod)),
    })
}

#[cfg(test)]
#[path = "jinja_compat_tests.rs"]
mod tests;
