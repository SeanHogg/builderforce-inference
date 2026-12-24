//! The vectors are `@builderforce/model-artifact` `digest.test.ts`'s, ported unchanged.

use std::fs;

use super::*;

/// sha256("a"), sha256("b"), and sha256(raw(sha256 "a") ‖ raw(sha256 "b")).
const SHA_A: &str = "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb";
const SHA_B: &str = "3e23e8160039594a33894f6564e1b1348bbd7a0088d42c4acb73eeaed59c009d";
const COMPOSITE_AB: &str = "e5a01fee14e0ed5c48714f22180f25ad8365b53f9779f79dc4a3d7e93963f94a";
const COMPOSITE_A: &str = "bf5d3affb73efd2ec6c36ad3112dd933efed63c4e1cbffcfa88e2759c144f2d8";

const PARTS: DigestAlg = DigestAlg::Sha256Parts32MiB;

fn digest(bytes: &[u8], alg: DigestAlg) -> String {
    digest_reader(bytes, &alg).unwrap().0
}

/// `bytes` under `sha256-parts-*` with `part_bytes`-long parts, fed `chunk` bytes at a time.
fn parts_of(bytes: &[u8], part_bytes: u64, chunk: usize) -> String {
    let mut d = Digester::with_part_bytes(true, part_bytes);
    for piece in bytes.chunks(chunk) {
        d.update(piece);
    }
    d.finish()
}

/// The composite the contract defines, computed directly: sha256 over the raw part digests.
fn composite<T: AsRef<[u8]>>(parts: &[T]) -> String {
    let mut over = Sha256::new();
    for part in parts {
        over.update(Sha256::digest(part.as_ref()));
    }
    hex::encode(over.finalize())
}

fn entry(path: &str, sha256: &str, bytes: u64, digest_alg: Option<DigestAlg>) -> ArtifactFile {
    ArtifactFile { path: path.into(), sha256: sha256.into(), bytes, digest_alg }
}

#[test]
fn the_ported_vectors_sha256_and_the_composite_of_raw_part_digests() {
    assert_eq!(digest(b"a", DigestAlg::Sha256), SHA_A);
    assert_eq!(digest(b"b", DigestAlg::Sha256), SHA_B);
    // A file shorter than one part has the composite of its single part digest.
    assert_eq!(digest(b"a", PARTS), COMPOSITE_A);
    // Two parts "a" and "b": sha256 over the RAW digests (not their hex), in order.
    assert_eq!(parts_of(b"ab", 1, 2), COMPOSITE_AB);
    assert_eq!(composite(&[b"a", b"b"]), COMPOSITE_AB);
}

#[test]
fn the_composite_is_order_sensitive() {
    assert_ne!(parts_of(b"ba", 1, 2), COMPOSITE_AB);
}

#[test]
fn an_empty_file_is_one_empty_part() {
    assert_eq!(digest(b"", PARTS), composite(&[b""]));
    assert_eq!(digest(b"", DigestAlg::Sha256), hex::encode(Sha256::digest(b"")));
}

#[test]
fn parts_split_at_the_fixed_part_size_whatever_the_read_chunking() {
    let part = DIGEST_PART_BYTES as usize;
    let bytes = vec![7u8; part + 3];
    let want = composite(&[&bytes[..part], &bytes[part..]]);
    assert_eq!(digest(&bytes, PARTS), want, "the last part may be short");
    assert_eq!(parts_of(&bytes, DIGEST_PART_BYTES, 1_000_003), want, "reads that straddle a part boundary");
    // Exactly one full part is one part, not one plus an empty one.
    assert_eq!(digest(&bytes[..part], PARTS), composite(&[&bytes[..part]]));
    // Small parts, odd chunking: still the composite of the fixed parts.
    let small = b"abcdefghij";
    assert_eq!(parts_of(small, 4, 3), composite(&[&small[..4], &small[4..8], &small[8..]]));
    assert_eq!(parts_of(small, 5, 7), composite(&[b"abcde", b"fghij"]));
}

#[test]
fn a_file_is_hashed_streamed_and_its_byte_count_returned() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.bin");
    fs::write(&path, b"a").unwrap();
    assert_eq!(digest_file(&path, &DigestAlg::Sha256).unwrap(), SHA_A);
    assert_eq!(digest_file(&path, &PARTS).unwrap(), COMPOSITE_A);
    assert_eq!(digest_reader(&b"abc"[..], &DigestAlg::Sha256).unwrap().1, 3);
    assert!(digest_file(&dir.path().join("missing"), &DigestAlg::Sha256).is_err());
}

#[test]
fn regression_an_unknown_alg_cannot_be_computed_and_fails_only_verification() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.bin");
    fs::write(&path, b"a").unwrap();
    let blake = DigestAlg::Unknown("blake3".into());
    let err = digest_file(&path, &blake).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    assert_eq!(err.to_string(), "unsupported digestAlg blake3");
    assert!(Digester::new(&blake).is_err());
    // verify fails that file with the reason, whatever its size or digest.
    assert_eq!(verify_file(&path, &entry("a.bin", SHA_A, 1, Some(blake.clone()))), Err("a.bin: unsupported digestAlg blake3".into()));
    assert_eq!(verify_file(&path, &entry("a.bin", SHA_A, 9, Some(blake))), Err("a.bin: unsupported digestAlg blake3".into()));
}

#[test]
fn verify_file_checks_the_size_then_the_digest_under_its_algorithm() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.bin");
    fs::write(&path, b"a").unwrap();
    // Absent digestAlg reads as sha256; the manifest's hex compares lowercase.
    assert_eq!(verify_file(&path, &entry("a.bin", SHA_A, 1, None)), Ok(()));
    assert_eq!(verify_file(&path, &entry("a.bin", &SHA_A.to_uppercase(), 1, None)), Ok(()));
    assert_eq!(verify_file(&path, &entry("a.bin", COMPOSITE_A, 1, Some(PARTS))), Ok(()));
    // A mismatch names the file, the algorithm and both digests.
    let wrong = verify_file(&path, &entry("a.bin", SHA_A, 1, Some(PARTS))).unwrap_err();
    assert_eq!(wrong, format!("a.bin: sha256-parts-32MiB {COMPOSITE_A} does not match the manifest's {SHA_A}"));
    let size = verify_file(&path, &entry("a.bin", SHA_A, 2, None)).unwrap_err();
    assert_eq!(size, "a.bin: 1 bytes on disk, the manifest says 2", "a size mismatch never verifies");
    assert!(verify_file(&dir.path().join("gone"), &entry("gone", SHA_A, 1, None)).unwrap_err().starts_with("gone: "));
}

#[test]
fn verify_artifact_reports_every_file_and_never_reads_outside_the_artifact() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.bin"), b"a").unwrap();
    fs::write(dir.path().join("b.bin"), b"b").unwrap();
    let mut m = ArtifactManifest::from_json(br#"{"id":"x","tenantId":1,"format":"gguf","architecture":"qwen3","license":"mit"}"#).unwrap();
    m.files = vec![entry("a.bin", SHA_A, 1, None), entry("b.bin", SHA_A, 1, None), entry("../a.bin", SHA_A, 1, None)];
    let results = verify_artifact(dir.path(), &m);
    let paths: Vec<&str> = results.iter().map(|(p, _)| p.as_str()).collect();
    assert_eq!(paths, vec!["a.bin", "b.bin", "../a.bin"]);
    assert_eq!(results[0].1, Ok(()));
    assert!(results[1].1.as_ref().unwrap_err().contains("does not match"), "{:?}", results[1].1);
    assert!(results[2].1.as_ref().unwrap_err().contains("leaves the artifact directory"), "{:?}", results[2].1);
}

#[cfg(unix)]
#[test]
fn regression_verify_never_reads_a_file_symlinked_out_of_the_artifact() {
    let root = tempfile::tempdir().unwrap();
    fs::write(root.path().join("secret"), b"a").unwrap();
    let dir = root.path().join("art");
    fs::create_dir_all(&dir).unwrap();
    std::os::unix::fs::symlink(root.path().join("secret"), dir.join("a.bin")).unwrap();
    let mut m = ArtifactManifest::from_json(br#"{"id":"x","tenantId":1,"format":"gguf","architecture":"qwen3","license":"mit"}"#).unwrap();
    m.files = vec![entry("a.bin", SHA_A, 1, None)];
    let results = verify_artifact(&dir, &m);
    // Before, its digest matched (the link's target was read) and it verified.
    assert!(results[0].1.as_ref().unwrap_err().contains("resolves outside the artifact directory"), "{:?}", results[0].1);
}

#[test]
fn digest_alg_ids_are_the_contracts() {
    assert_eq!(DigestAlg::default(), DigestAlg::Sha256);
    // regression: an unknown value is kept (forward-compatible), not refused.
    for alg in [DigestAlg::Sha256, PARTS, DigestAlg::Unknown("md5".into())] {
        assert_eq!(serde_json::to_value(&alg).unwrap(), serde_json::json!(alg.id()));
        assert_eq!(serde_json::from_value::<DigestAlg>(serde_json::json!(alg.id())).unwrap(), alg);
    }
    assert_eq!(serde_json::from_value::<DigestAlg>(serde_json::json!("md5")).unwrap(), DigestAlg::Unknown("md5".into()));
    assert!(serde_json::from_value::<DigestAlg>(serde_json::json!(5)).is_err(), "not a string is still malformed");
}
