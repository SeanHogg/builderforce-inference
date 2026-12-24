//! Parity with BuilderForce's `tenantManifestProblem` / `isSafeArtifactPath` beyond the
//! golden fixture's own run (`tests/manifest_golden.rs`): each case here was judged one way
//! by bfi and the other by the TypeScript host before.

use super::super::*;
use super::adapter_manifest;

/// `from_json_in` of `v` in the adapter's own folder.
fn stored(v: &Value) -> Result<ArtifactManifest, String> {
    ArtifactManifest::from_json_in("art_lora1", v.to_string().as_bytes())
}

#[test]
fn regression_a_positional_array_or_a_non_object_part_is_refused() {
    // regression: serde's derive read a struct from a positional array; TypeScript refuses it.
    let positional = json!(["art_lora1", 1, "gguf", "qwen3", null, null, [{ "path": "model.gguf", "sha256": "a".repeat(64), "bytes": 6 }], "apache-2.0"]);
    assert!(stored(&positional).unwrap_err().contains("is not a JSON object"));
    for (field, value, why) in [
        ("files", json!([["model.gguf", "a".repeat(64), 6]]), "lists a file that is not an object"),
        ("provenance", json!([]), "provenance is not an object"),
        ("base", json!(["main", "sha256:ab"]), "base is not an object"),
        ("metrics", json!(["held-out", 1]), "metrics is not an object"),
    ] {
        let mut v = adapter_manifest();
        v[field] = value;
        let reason = stored(&v).unwrap_err();
        assert!(reason.contains(why), "{field}: {reason}");
    }
}

#[test]
fn regression_every_metric_value_must_be_a_number_and_an_unknown_numeric_key_is_kept_out() {
    // regression: serde ignored an unknown key whatever its value; TypeScript refuses a
    // non-numeric one.
    let mut v = adapter_manifest();
    v["metrics"]["metrics"]["note"] = json!("x");
    assert!(stored(&v).unwrap_err().contains("metrics.metrics.note is not a number"));
    v["metrics"]["metrics"]["note"] = json!(0.25);
    assert!(stored(&v).is_ok(), "an unknown numeric metric is valid on both sides");
    v["metrics"]["metrics"]["note"] = json!(null);
    assert!(stored(&v).is_ok(), "null reads as absent");
    v["metrics"]["metrics"] = json!([0.5]);
    assert!(stored(&v).unwrap_err().contains("metrics.metrics is not an object"));
}

#[test]
fn regression_tenant_id_and_rows_are_held_to_js_safe_integers() {
    let mut v = adapter_manifest();
    v["tenantId"] = json!(MAX_SAFE_INTEGER);
    assert!(stored(&v).is_ok());
    v["tenantId"] = json!(-(MAX_SAFE_INTEGER as i64));
    assert!(stored(&v).is_ok());
    v["tenantId"] = json!(MAX_SAFE_INTEGER + 1);
    assert!(stored(&v).unwrap_err().contains("tenantId 9007199254740992 is outside"));

    let mut v = adapter_manifest();
    v["metrics"]["rows"] = json!(MAX_SAFE_INTEGER + 1);
    assert!(stored(&v).unwrap_err().contains("metrics rows 9007199254740992 is above"));
}

#[test]
fn regression_an_integral_float_number_is_read_as_typescript_reads_it() {
    // regression: `6.0` was refused (serde wants an integer token); JSON.parse reads it as 6.
    let mut v = adapter_manifest();
    v["files"][1]["bytes"] = json!(6.0);
    v["tenantId"] = json!(42.0);
    v["metrics"]["rows"] = json!(120.0);
    let m = stored(&v).expect("integral floats are whole numbers");
    assert_eq!((m.files[1].bytes, m.tenant_id, m.metrics.unwrap().rows), (6, 42, 120));
    v["files"][1]["bytes"] = json!(6.5);
    assert!(stored(&v).is_err(), "a fraction is still refused");
}

#[test]
fn regression_adapter_and_base_refs_are_safe_ids_and_a_repo_is_org_slash_name() {
    for (field, value, why) in [
        ("/adapterOf", "../art_base1", "adapterOf"),
        ("/base/hfRepo", "Qwen", "base.hfRepo"),
        ("/base/hfRepo", "Qwen/Qwen3/extra", "base.hfRepo"),
        ("/base/hfRepo", "../x", "base.hfRepo"),
    ] {
        // regression: each was accepted (any string); TypeScript now refuses each too.
        let mut v = adapter_manifest();
        *v.pointer_mut(field).unwrap_or_else(|| panic!("{field} is in the adapter manifest")) = json!(value);
        let reason = stored(&v).unwrap_err();
        assert!(reason.contains(why), "{value}: {reason}");
    }
}

#[test]
fn regression_a_base_artifact_id_must_be_a_safe_id() {
    let mut v = adapter_manifest();
    v["base"]["artifactId"] = json!("a.b");
    assert!(stored(&v).unwrap_err().contains("base.artifactId \"a.b\" is not an artifact id"));
    v["base"]["artifactId"] = json!("art_base1");
    assert!(stored(&v).is_ok());
}

#[test]
fn is_hf_repo_is_one_org_slash_name() {
    for ok in ["Qwen/Qwen3-0.6B", "a/b", "org_1/m.v2-GGUF", "0/9"] {
        assert!(is_hf_repo(ok), "{ok}");
    }
    for bad in ["", "Qwen", "/m", "o/", "o/m/x", ".o/m", "o/.m", "o/-m", "o m/x", "o/m:Q4", "é/m"] {
        assert!(!is_hf_repo(bad), "{bad:?}");
    }
}

#[test]
fn tenant_artifact_id_is_the_inverse_of_tenant_model_name() {
    assert_eq!(tenant_artifact_id(&tenant_model_name("art_1")), Some("art_1"));
    assert_eq!(tenant_artifact_id("tenant/"), Some(""), "the rest as written");
    assert_eq!(tenant_artifact_id("tenant/a/b.gguf"), Some("a/b.gguf"));
    for not in ["tenant", "tenantx/a", "Tenant/a", "x/tenant/a", ""] {
        assert_eq!(tenant_artifact_id(not), None, "{not:?}");
    }
}
