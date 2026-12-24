use super::*;

mod parity;

/// A tenant LoRA adapter's manifest, as BuilderForce writes it.
pub(crate) fn adapter_manifest() -> Value {
    json!({
        "id": "art_lora1",
        "tenantId": 42,
        "format": "lora-adapter",
        "architecture": "qwen3",
        "base": { "hfRepo": "Qwen/Qwen3-0.6B", "revision": "main", "fingerprint": "sha256:ab" },
        "adapterOf": "art_base1",
        "files": [
            { "path": "adapter_config.json", "sha256": "1".repeat(64), "bytes": 300 },
            { "path": "adapter_model.safetensors", "sha256": "2".repeat(64), "bytes": 4096 }
        ],
        "license": "apache-2.0",
        "provenance": { "jobId": "job_9", "datasetDigest": "sha256:cd" },
        "metrics": {
            "suite": "held-out", "rows": 120, "metrics": { "exact": 0.5, "rougeL": 0.75 },
            "scored": true, "engine": "bfi", "artifactDigest": "sha256:ef"
        }
    })
}

#[test]
fn regression_the_manifest_reads_the_typescript_field_names() {
    let m = ArtifactManifest::from_json(adapter_manifest().to_string().as_bytes()).unwrap();
    assert_eq!(m.format, ArtifactFormat::LoraAdapter);
    assert_eq!(m.tenant_id, 42);
    assert_eq!(m.base.as_ref().unwrap().hf_repo.as_deref(), Some("Qwen/Qwen3-0.6B"));
    assert_eq!(m.provenance.job_id.as_deref(), Some("job_9"));
    assert_eq!(m.metrics.as_ref().unwrap().metrics.rouge_l, Some(0.75));
    assert_eq!(m.base_artifact(), Some("art_base1"), "adapterOf wins");
    assert_eq!(m.model_name(), "tenant/art_lora1");
    // And writes them back unchanged.
    assert_eq!(serde_json::to_value(&m).unwrap(), adapter_manifest());
}

#[test]
fn only_gguf_and_adapters_are_served_by_bfi() {
    let served: Vec<&str> = [
        ArtifactFormat::Evermind,
        ArtifactFormat::Gguf,
        ArtifactFormat::Onnx,
        ArtifactFormat::Safetensors,
        ArtifactFormat::LoraAdapter,
        ArtifactFormat::HfBundle,
    ]
    .into_iter()
    .filter(|f| f.served_by_bfi())
    .map(ArtifactFormat::id)
    .collect();
    assert_eq!(served, vec!["gguf", "lora-adapter"]);
    assert!(ArtifactManifest::from_json(br#"{"id":"x","tenantId":1,"format":"tflite","architecture":"a","license":"l"}"#).is_err());
}

#[test]
fn is_safe_artifact_id_is_ascii_word_and_dash() {
    for ok in ["base1", "legacy-1", "art_lora1", "A-Z_09"] {
        assert!(is_safe_artifact_id(ok), "{ok}");
    }
    for bad in ["", "a.b", "a b", "a/b", "..", "é", "a\u{0}"] {
        assert!(!is_safe_artifact_id(bad), "{bad:?}");
    }
    assert_eq!(tenant_model_name("b1"), "tenant/b1");
}

#[test]
fn regression_an_unsafe_folder_or_a_non_hex_sha256_refuses_a_stored_manifest() {
    let mut m = adapter_manifest();
    m["id"] = json!("a.b");
    let reason = ArtifactManifest::from_json_in("a.b", m.to_string().as_bytes()).unwrap_err();
    assert!(reason.contains("is not an artifact id"), "{reason}");
    for sha in ["aa".to_string(), "A".repeat(64), "g".repeat(64), "a".repeat(65)] {
        let mut m = adapter_manifest();
        m["files"][0]["sha256"] = json!(&sha);
        let reason = ArtifactManifest::from_json_in("art_lora1", m.to_string().as_bytes()).unwrap_err();
        assert!(reason.contains("is not 64 lowercase hex"), "{sha}: {reason}");
    }
}

#[test]
fn is_gguf_matches_the_extension_in_any_case() {
    let file = |path: &str| ArtifactFile { path: path.into(), sha256: String::new(), bytes: 1, digest_alg: None };
    assert!(file("m.gguf").is_gguf() && file("sub/M.GGUF").is_gguf() && file("m.GgUf").is_gguf());
    assert!(!file("m.gguf.part").is_gguf() && !file("gguf").is_gguf());
}

#[test]
fn regression_one_tenant_folder_rule_any_case_and_windows_trailing_dots_or_spaces() {
    for yes in ["tenant", "Tenant", "TENANT", "tenant.", "tenant ", "tenant. .", "TeNaNt.."] {
        assert!(is_tenant_dir_name(yes), "{yes:?}");
    }
    for no in ["", "tenants", "tenantx", ".tenant", " tenant", "ten ant", "tenant/x", "tenant\u{A0}"] {
        assert!(!is_tenant_dir_name(no), "{no:?}");
    }
}

#[test]
fn regression_under_store_tenant_is_the_one_rule_for_a_resolved_path() {
    // regression: the walk asked `starts_with(<store>/tenant)` (case-sensitive) while a
    // request name asked the any-case first-segment rule, so a link into `Tenant/` was
    // listed by one and refused by the other.
    let root = Path::new("store");
    for yes in ["store/tenant/x.gguf", "store/Tenant/x.gguf", "store/TENANT./a/b.gguf", "store/tenant "] {
        assert!(under_store_tenant(Path::new(yes), root), "{yes:?}");
    }
    for no in ["store/org--m/tenant/x.gguf", "store/tenants/x.gguf", "store", "elsewhere/tenant/x.gguf", "store2/tenant/x.gguf"] {
        assert!(!under_store_tenant(Path::new(no), root), "{no:?}");
    }
}

#[test]
fn is_trace_id_is_32_lowercase_hex() {
    assert!(is_trace_id("0123456789abcdef0123456789abcdef"));
    assert!(!is_trace_id("0123456789ABCDEF0123456789abcdef"), "uppercase");
    assert!(!is_trace_id("0123456789abcdef"), "short");
    assert!(!is_trace_id("0123456789abcdef0123456789abcdeg"), "not hex");
    assert!(!is_trace_id(""));
}

#[test]
fn regression_a_stored_manifest_must_name_its_folder_list_files_and_carry_a_valid_trace() {
    let ok = adapter_manifest();
    assert!(ArtifactManifest::from_json_in("art_lora1", ok.to_string().as_bytes()).is_ok());

    // Each was accepted before (from_json has no folder); BuilderForce refuses each.
    let reason = ArtifactManifest::from_json_in("evil", ok.to_string().as_bytes()).unwrap_err();
    assert!(reason.contains("names artifact art_lora1, not this folder"), "{reason}");

    let mut empty = adapter_manifest();
    empty["files"] = json!([]);
    let reason = ArtifactManifest::from_json_in("art_lora1", empty.to_string().as_bytes()).unwrap_err();
    assert!(reason.contains("lists no files"), "{reason}");
    empty.as_object_mut().unwrap().remove("files");
    assert!(ArtifactManifest::from_json_in("art_lora1", empty.to_string().as_bytes()).unwrap_err().contains("lists no files"));

    let mut traced = adapter_manifest();
    traced["traceId"] = json!("not-a-trace");
    let reason = ArtifactManifest::from_json_in("art_lora1", traced.to_string().as_bytes()).unwrap_err();
    assert!(reason.contains("traceId"), "{reason}");
    traced["traceId"] = json!("0123456789abcdef0123456789abcdef");
    assert!(ArtifactManifest::from_json_in("art_lora1", traced.to_string().as_bytes()).is_ok());

    // regression: a size above JS's safe-integer limit was accepted; TypeScript refuses it.
    let mut huge = adapter_manifest();
    huge["files"][0]["bytes"] = json!(MAX_SAFE_BYTES);
    assert!(ArtifactManifest::from_json_in("art_lora1", huge.to_string().as_bytes()).is_ok(), "the limit itself is accepted");
    huge["files"][0]["bytes"] = json!(MAX_SAFE_BYTES + 1);
    let reason = ArtifactManifest::from_json_in("art_lora1", huge.to_string().as_bytes()).unwrap_err();
    assert!(reason.contains("is above 9007199254740991"), "{reason}");

    // The plain parse stays lenient (manifests built in memory, never read from a folder).
    assert!(ArtifactManifest::from_json(empty.to_string().as_bytes()).is_ok());
}

#[test]
fn regression_digest_alg_is_read_absent_means_sha256_and_unknown_is_kept() {
    // Absent: sha256, and written back absent (a manifest round-trips unchanged).
    let m = ArtifactManifest::from_json(adapter_manifest().to_string().as_bytes()).unwrap();
    assert_eq!(m.files[0].digest_alg, None);
    assert_eq!(m.files[0].alg(), DigestAlg::Sha256);
    assert!(serde_json::to_value(&m).unwrap()["files"][0].get("digestAlg").is_none());

    let mut v = adapter_manifest();
    v["files"][0]["digestAlg"] = json!("sha256");
    v["files"][1]["digestAlg"] = json!("sha256-parts-32MiB");
    let m = ArtifactManifest::from_json(v.to_string().as_bytes()).unwrap();
    assert_eq!(m.files[0].alg(), DigestAlg::Sha256);
    assert_eq!(m.files[1].alg(), DigestAlg::Sha256Parts32MiB);
    assert_eq!(serde_json::to_value(&m).unwrap(), v, "written back as the TypeScript spells it");

    // regression: an unknown digestAlg no longer refuses the manifest (the model must stay
    // servable); it is kept, and written back, as the manifest spelled it.
    v["files"][1]["digestAlg"] = json!("sha512");
    let m = ArtifactManifest::from_json(v.to_string().as_bytes()).expect("an unknown digestAlg is accepted");
    assert_eq!(m.files[1].alg(), DigestAlg::Unknown("sha512".into()));
    assert_eq!(serde_json::to_value(&m).unwrap(), v, "round-trips unchanged");
}

#[test]
fn provenance_json_and_summary() {
    let m = ArtifactManifest::from_json(adapter_manifest().to_string().as_bytes()).unwrap();
    let p = Provenance { manifest: m, dir: PathBuf::from("tenant/art_lora1") };
    let v = p.to_json();
    assert_eq!(v["artifactId"], "art_lora1");
    assert_eq!(v["format"], "lora-adapter");
    assert_eq!(v["adapterOf"], "art_base1");
    assert_eq!(v["base"]["hfRepo"], "Qwen/Qwen3-0.6B");
    assert_eq!(v["license"], "apache-2.0");
    assert_eq!(v["metrics"]["scored"], true);
    assert_eq!(v["provenance"]["jobId"], "job_9");
    assert_eq!(p.summary(), "lora-adapter · qwen3 · over art_base1 · apache-2.0 · exact=0.500 rougeL=0.750");
}

#[test]
fn regression_trace_id_is_read_round_tripped_and_optional() {
    // Absent (a manifest written before the field): None, and written back absent.
    let m = ArtifactManifest::from_json(adapter_manifest().to_string().as_bytes()).unwrap();
    assert_eq!(m.trace_id, None);
    assert!(serde_json::to_value(&m).unwrap().get("traceId").is_none());
    assert!(Provenance { manifest: m, dir: PathBuf::from("tenant/art_lora1") }.to_json().get("traceId").is_none());

    // Present: read under the TypeScript name, written back unchanged, and shown in the provenance block.
    let mut v = adapter_manifest();
    v["traceId"] = json!("0123456789abcdef0123456789abcdef");
    let m = ArtifactManifest::from_json(v.to_string().as_bytes()).unwrap();
    assert_eq!(m.trace_id.as_deref(), Some("0123456789abcdef0123456789abcdef"));
    assert_eq!(serde_json::to_value(&m).unwrap(), v, "round-trips as the TypeScript spells it");
    let p = Provenance { manifest: m, dir: PathBuf::from("tenant/art_lora1") };
    assert_eq!(p.to_json()["traceId"], "0123456789abcdef0123456789abcdef");
}
