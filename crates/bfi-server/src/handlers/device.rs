//! The device keys of an `/api/ps` row.

use bfi_runtime::DeviceReport;
use serde_json::{json, Value};

/// Put `device`, `adapter`, `deviceReason` and `features` in `v`: null for what `report` does
/// not say.
pub(super) fn device_into(report: &DeviceReport, v: &mut Value) {
    let features = report.features.iter().map(|f| json!({ "name": f.name, "on": f.on, "reason": f.reason }));
    v["device"] = json!(report.device);
    v["adapter"] = json!(report.adapter);
    v["deviceReason"] = json!(report.reason);
    v["features"] = features.collect();
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use bfi_runtime::{DeviceUsage, FeatureState};

    use super::*;
    use crate::engine_port::scripted::{Scripted, DEVICE};
    use crate::test_support::{get, install, post, serving, serving_engine};
    use crate::{AppState, ServerConfig};

    fn gpu_report() -> DeviceReport {
        DeviceReport {
            device: "vulkan".into(),
            adapter: Some("Radeon".into()),
            reason: Some("BFI_BACKEND".into()),
            features: vec![
                FeatureState { name: "prefix_cache", on: true, asked: true, reason: None },
                FeatureState { name: "speculation", on: false, asked: false, reason: Some("no batched verify".into()) },
            ],
        }
    }

    async fn json_of(state: &AppState, uri: &str) -> Value {
        serde_json::from_str(&get(state, uri).await.1).unwrap()
    }

    #[tokio::test]
    async fn regression_ps_says_the_device_why_and_what_is_off() {
        let state = serving_engine(Scripted { report: Some(gpu_report()), ..Scripted::saying(&["x"], 7) });
        let ps = json_of(&state, "/api/ps").await;
        let v = &ps["models"][0];
        assert_eq!((&v["device"], &v["adapter"], &v["deviceReason"]), (&json!("vulkan"), &json!("Radeon"), &json!("BFI_BACKEND")), "{v}");
        assert_eq!(
            v["features"],
            json!([
                { "name": "prefix_cache", "on": true, "reason": null },
                { "name": "speculation", "on": false, "reason": "no batched verify" }
            ])
        );
    }

    #[tokio::test]
    async fn regression_health_needs_no_key_so_it_names_the_device_and_nothing_else_of_the_machine() {
        // regression: it showed the GPU's name and why it was chosen to anyone who asked.
        let state = AppState::new(ServerConfig { api_key: Some("secret".into()), ..ServerConfig::default() });
        install(&state, "m", Scripted { report: Some(gpu_report()), ..Scripted::saying(&["x"], 7) });
        assert_eq!(get(&state, "/api/ps").await.0, StatusCode::UNAUTHORIZED);
        assert_eq!(json_of(&state, "/health").await, json!({ "status": "ok", "engine": "bfi", "device": "vulkan" }));
    }

    #[tokio::test]
    async fn health_without_a_loaded_model_has_no_device() {
        let v = json_of(&AppState::new(ServerConfig::default()), "/health").await;
        assert_eq!(v, json!({ "status": "ok", "engine": "bfi", "device": null }));
    }

    #[tokio::test]
    async fn regression_the_device_figures_are_the_measured_ones_or_null() {
        const CHAT: &str = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
        let usage = DeviceUsage { gpu_busy_ms: Some(2.5), gpu_peak_bytes: Some(4096) };
        let measured = serving_engine(Scripted { device_usage: usage, ..Scripted::saying(&["x"], 7) });
        for (state, busy, peak) in [(measured, json!(2.5), json!(4096)), (serving(&["x"]), Value::Null, Value::Null)] {
            let (_, body) = post(&state, "/v1/chat/completions", CHAT).await;
            let answer: Value = serde_json::from_str(&body).unwrap();
            let timings = answer["timings"].as_object().expect("timings");
            assert_eq!(timings.get("device"), Some(&json!(DEVICE)), "{body}");
            assert_eq!((timings.get("gpuBusyMs"), timings.get("gpuPeakBytes")), (Some(&busy), Some(&peak)), "{body}");
            let ps = json_of(&state, "/api/ps").await;
            assert_eq!(ps["models"][0].get("vramBytes"), Some(&peak), "{ps}");
        }
    }
}
