//! `bfi ps`: the models a running server has loaded, as its `/api/ps` reports them.

use anyhow::{bail, Context, Result};
use serde_json::Value;

use crate::store::format_bytes;

pub fn run(port: u16) -> Result<()> {
    let url = format!("http://127.0.0.1:{port}/api/ps");
    let body: Value = match ureq::get(&url).call() {
        Ok(resp) => resp.into_json().context("/api/ps JSON")?,
        Err(ureq::Error::Status(status, resp)) => {
            bail!("server HTTP {status}: {}", resp.into_string().unwrap_or_default());
        }
        Err(e) => {
            eprintln!("bfi ps: server not running at {url} ({e})");
            Value::Null
        }
    };
    println!("{}", table(&body));
    Ok(())
}

/// The table for the reply `body` of `/api/ps`.
fn table(body: &Value) -> String {
    let mut lines = vec![line(["NAME", "DEVICE", "RAM", "VRAM", "TOK/S", "WHY"])];
    let models = body.get("models").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
    if models.is_empty() {
        lines.push("(no models loaded)".into());
    }
    lines.extend(models.iter().map(row));
    lines.join("\n")
}

/// One loaded model. Its device is the server's to say: a server too old to say it leaves
/// it unknown, since this process's own `BFI_BACKEND` is not the server's. Its memory is a
/// figure for the model or `-`, never the whole machine's.
fn row(m: &Value) -> String {
    let text = |keys: &[&str]| keys.iter().find_map(|k| m.get(k)).and_then(Value::as_str);
    let tok = m.get("tokPerSec").or_else(|| m.get("tok_s")).and_then(Value::as_f64);
    let bytes = |key: &str| m.get(key).and_then(Value::as_u64).map_or_else(|| "-".into(), format_bytes);
    line([
        text(&["name", "model"]).unwrap_or("?"),
        text(&["device"]).unwrap_or("unknown"),
        &bytes("ramBytes"),
        &bytes("vramBytes"),
        &tok.map_or_else(|| "-".into(), |t| format!("{t:.1}")),
        text(&["deviceReason"]).unwrap_or("-"),
    ])
}

/// WHY is last: it is a sentence, and no column follows it.
fn line([name, device, ram, vram, tok, why]: [&str; 6]) -> String {
    format!("{name:<24} {device:<8} {ram:>10} {vram:>10} {tok:>8}  {why}")
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn regression_a_reply_without_a_device_shows_unknown() {
        // regression: a missing device was filled in from this process's `BFI_BACKEND`.
        let shown = table(&json!({ "models": [{ "name": "m" }, { "name": "n", "device": null }] }));
        let rows: Vec<Vec<&str>> = shown.lines().skip(1).map(|l| l.split_whitespace().take(2).collect()).collect();
        assert_eq!(rows, [["m", "unknown"], ["n", "unknown"]], "{shown}");
    }

    #[test]
    fn regression_a_model_without_a_memory_figure_shows_none() {
        // regression: RAM was the whole machine's used memory, the same for every model.
        assert_eq!(row(&json!({ "name": "m", "device": "cpu" })).split_whitespace().collect::<Vec<_>>(), ["m", "cpu", "-", "-", "-", "-"]);
    }

    #[test]
    fn regression_ps_says_why_the_server_chose_the_device() {
        let shown = table(&json!({ "models": [{ "name": "m", "device": "vulkan", "deviceReason": "BFI_BACKEND names it" }, { "name": "n", "deviceReason": null }] }));
        let lines: Vec<&str> = shown.lines().collect();
        assert!(lines[0].ends_with("  WHY") && lines[1].ends_with("  BFI_BACKEND names it") && lines[2].ends_with("  -"), "{shown}");
    }

    #[test]
    fn the_table_keeps_its_columns() {
        let m = json!({ "model": "m", "device": "vulkan", "tokPerSec": 12.34, "ramBytes": 2048, "vramBytes": 0 });
        let (two, zero) = (format_bytes(2048), format_bytes(0));
        assert_eq!(row(&m), format!("{:<24} {:<8} {:>10} {:>10} {:>8}  -", "m", "vulkan", two, zero, "12.3"));
        for nothing in [json!({ "models": [] }), Value::Null] {
            assert_eq!(table(&nothing).lines().last(), Some("(no models loaded)"));
        }
    }
}
