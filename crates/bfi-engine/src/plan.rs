//! `BfiEngine.contextFor`: `bfi_models::kv_plan::served_context` (and
//! `SequenceShape::cpu_served_context` for `backend: 'cpu'`) over a caller-supplied shape, so a host can
//! predict the served context before downloading a model — the same function `load`
//! plans with.

use bfi_models::kv_plan::{kv_buffer_limit, served_context, KvShape, KvValues, SequenceShape, DEFAULT_KV_BUDGET_BYTES};
use serde_json::Value;

use crate::host::HostProfile;

fn num(o: &Value, key: &str) -> Option<f64> {
    o.get(key).and_then(Value::as_f64).filter(|v| v.is_finite() && *v >= 0.0)
}

/// Missing / invalid shape fields yield 0. Of the `layers`, `recurrentLayers` (0 when not
/// given) have no K/V and keep `recurrentLayerBytes` each, out of the same budget.
///
/// The per-buffer cap is [`kv_buffer_limit`] — the same `min(binding, buffer)` `load`
/// applies to the adapter — over:
/// - binding: `maxStorageBufferBindingSizeBytes`;
/// - buffer: `maxBufferSizeBytes`, else the deprecated `maxBufferBytes`.
///
/// `maxBufferBytes` is the alias `BfiSupport` has always carried, where it means
/// `maxBufferSize`; older callers passed it here alone as the binding limit, and alone it
/// is still used as the cap. When a binding limit is also given it is min-ed in, so
/// `contextFor` never predicts more than `load` serves (`{ ...support, ...shape }`
/// predicts exactly what `load` plans).
pub fn context_for(o: &Value, profile: &HostProfile) -> usize {
    let (Some(layers), Some(kv_heads), Some(head_dim), Some(trained)) = (
        num(o, "layers"),
        num(o, "kvHeads"),
        num(o, "headDim"),
        num(o, "trainedContext"),
    ) else {
        return 0;
    };
    let recurrent = num(o, "recurrentLayers").unwrap_or(0.0).min(layers);
    let shape = SequenceShape {
        kv: KvShape {
            n_layer: layers as usize - recurrent as usize,
            n_head_kv: kv_heads as usize,
            head_dim: head_dim as usize,
            // Every attention layer accepted here has a separate value tensor.
            values: KvValues::Separate,
            trained_ctx: trained as usize,
        },
        recurrent_bytes: (recurrent as u64).saturating_mul(num(o, "recurrentLayerBytes").unwrap_or(0.0) as u64),
    };
    let cpu = o.get("backend").and_then(Value::as_str) == Some("cpu");
    // A fully recurrent model needs its fixed state cost and a CPU backend.
    // Zero attention dimensions with omitted recurrentLayers are incomplete too.
    if shape.kv.n_layer == 0 {
        if !cpu || shape.recurrent_bytes == 0 {
            return 0;
        }
    } else if shape.kv.n_head_kv == 0 || shape.kv.head_dim == 0 {
        return 0;
    }
    if cpu {
        // What a CPU `load` serves: its KV type (`kvDtype`, as `load` parses it), no
        // storage-binding cap.
        let opts = crate::load_options::LoadOptions::from_json(Some(o));
        return shape.cpu_served_context(opts.cpu_kv_budget(profile), opts.cpu_kv_dtype());
    }
    let budget = num(o, "kvBudgetBytes").map(|v| v as u64).unwrap_or(DEFAULT_KV_BUDGET_BYTES);
    let binding = num(o, "maxStorageBufferBindingSizeBytes").map(|v| v as u64);
    let buffer = num(o, "maxBufferSizeBytes")
        .or_else(|| num(o, "maxBufferBytes"))
        .map(|v| v as u64);
    let max_buffer = kv_buffer_limit(binding, buffer);
    let f16 = o.get("f16").and_then(Value::as_bool).unwrap_or(false);
    served_context(&shape.kv, f16, shape.kv_budget(budget), max_buffer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const BONSAI_1_7B: (u64, u64, u64, u64) = (28, 8, 128, 32_768);

    fn shape(extra: Value) -> Value {
        let (l, k, h, t) = BONSAI_1_7B;
        let mut v = json!({ "layers": l, "kvHeads": k, "headDim": h, "trainedContext": t });
        for (key, val) in extra.as_object().unwrap() {
            v[key] = val.clone();
        }
        v
    }

    #[test]
    fn matches_the_documented_predictions() {
        // README: 18688 with f16, 9216 without; CPU 2304 under wasm's 512 MiB budget.
        assert_eq!(context_for(&shape(json!({ "f16": true })), &HostProfile::WASM), 18_688);
        assert_eq!(context_for(&shape(json!({})), &HostProfile::WASM), 9_216);
        assert_eq!(context_for(&shape(json!({ "backend": "cpu" })), &HostProfile::WASM), 2_304);
        // A q8_0 cache (34 bytes per 32 values) serves more context in the same budget, as `load` would.
        assert_eq!(context_for(&shape(json!({ "backend": "cpu", "kvDtype": "q8_0" })), &HostProfile::WASM), 8_704);
    }

    #[test]
    fn a_native_cpu_plans_on_the_larger_budget() {
        let native = HostProfile::native(16 << 30);
        assert!(context_for(&shape(json!({ "backend": "cpu" })), &native) > 2_304);
    }

    #[test]
    fn regression_a_recurrent_layer_is_not_counted_as_kv() {
        // regression: a hybrid model was predicted a cache for every layer, 4 times too many.
        let of = |extra: Value| context_for(&shape(extra), &HostProfile::WASM);
        let hybrid = |bytes: u64| json!({ "backend": "cpu", "recurrentLayers": 21, "recurrentLayerBytes": bytes });
        assert_eq!(of(hybrid(0)), 9_216, "7 of the 28 layers");
        // 21 MiB of the 512 MiB budget: 57_344 bytes a token.
        assert_eq!(of(hybrid(1 << 20)), 8_960);
        assert_eq!(of(json!({ "recurrentLayers": 21 })), 32_768, "the GPU's rule too: 9_216 with K/V in every layer");
        assert_eq!(of(json!({ "backend": "cpu", "recurrentLayers": 0 })), 2_304, "every layer has K/V");
    }

    #[test]
    fn regression_mamba_needs_fixed_state_at_every_context() {
        let of = |bytes| context_for(&json!({
            "backend": "cpu", "kvHeads": 0, "headDim": 0, "trainedContext": 2048,
            "layers": 24, "recurrentLayers": 24, "recurrentLayerBytes": 116_736, "kvBudgetBytes": bytes,
        }), &HostProfile::WASM);
        assert_eq!(of(2_801_664), 2048);
        assert_eq!(of(2_801_663), 0);
    }

    #[test]
    fn regression_mamba_requires_a_cpu_and_a_known_state_cost() {
        let mut o = json!({
            "kvHeads": 0, "headDim": 0, "trainedContext": 2048,
            "layers": 24, "recurrentLayers": 24, "recurrentLayerBytes": 116_736,
        });
        assert_eq!(context_for(&o, &HostProfile::WASM), 0, "default backend");
        for backend in [json!("webgpu"), json!("auto")] {
            o["backend"] = backend;
            assert_eq!(context_for(&o, &HostProfile::WASM), 0);
        }
        o["backend"] = json!("cpu");
        assert_eq!(context_for(&o, &HostProfile::WASM), 2048);
        for key in ["recurrentLayers", "recurrentLayerBytes"] {
            let mut incomplete = o.clone();
            incomplete.as_object_mut().unwrap().remove(key);
            assert_eq!(context_for(&incomplete, &HostProfile::WASM), 0, "{key}");
        }
    }

    #[test]
    fn an_incomplete_shape_predicts_nothing() {
        assert_eq!(context_for(&json!({ "layers": 28 }), &HostProfile::WASM), 0);
    }
}
