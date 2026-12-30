use super::*;
use clap::Parser;

fn fixture() -> Profile {
    let samples = schedule(8).into_iter().map(|threads| Sample {
        threads,
        device: "cpu".into(),
        output_hash: "af".repeat(32),
        cache_hit: false,
        pp_prompt_tokens: PP + 1,
        completion_tokens: TG,
        pp_tokens_per_sec: 100.0,
        tg_tokens_per_sec: if threads == 4 { 110.0 } else { 100.0 },
        first_token_ms: 20.0,
        resident_bytes: 1_000_000,
    }).collect();
    Profile { key: "test".into(), samples }
}

#[test]
fn regression_tune_rotates_counts_and_replays_the_observations() {
    let parsed = crate::Cli::try_parse_from(["bfi", "tune", "tiny"]).unwrap();
    assert!(matches!(parsed.cmd, crate::Commands::Tune { model } if model == "tiny"));
    assert_eq!(schedule(8), [8, 4, 1, 4, 1, 8, 1, 8, 4]);
    assert_eq!(schedule(2), [2, 1, 1, 2, 2, 1]);
    let saved = serde_json::to_vec(&fixture()).unwrap();
    let profile: Profile = serde_json::from_slice(&saved).unwrap();
    assert_eq!(profile.winner("test", 8).unwrap(), Some(4));
    assert!(profile.winner("another CPU or binary", 8).is_err());
    assert!(profile.winner("test", 6).is_err());
}

#[test]
fn regression_equal_ranges_small_gains_and_regressions_keep_the_default() {
    let mut profile = fixture();
    profile.samples[1].tg_tokens_per_sec = 100.0;
    assert_eq!(profile.winner("test", 8).unwrap(), None, "ranges touch");
    let disqualifiers: [fn(&mut Sample); 4] = [
        |s| s.tg_tokens_per_sec = 105.0,
        |s| s.pp_tokens_per_sec = 94.99,
        |s| s.first_token_ms = 21.01,
        |s| s.resident_bytes = 1_050_001,
    ];
    for change in disqualifiers {
        let mut profile = fixture();
        profile.samples.iter_mut().filter(|s| s.threads == 4).for_each(change);
        assert_eq!(profile.winner("test", 8).unwrap(), None);
    }
}

#[test]
fn regression_short_wrong_or_incomplete_trials_never_select_threads() {
    let invalid: [fn(&mut Sample); 9] = [
        |s| s.completion_tokens -= 1,
        |s| s.pp_prompt_tokens -= 1,
        |s| s.output_hash = "ba".repeat(32),
        |s| s.device = "gpu".into(),
        |s| s.cache_hit = true,
        |s| s.tg_tokens_per_sec = f64::NAN,
        |s| s.first_token_ms = 0.0,
        |s| s.resident_bytes = 0,
        |s| s.threads = usize::MAX,
    ];
    for change in invalid {
        let mut profile = fixture();
        change(&mut profile.samples[4]);
        assert!(profile.winner("test", 8).is_err());
    }
    let mut profile = fixture();
    profile.samples.pop();
    assert!(profile.winner("test", 8).is_err());
}

#[test]
fn regression_profile_identity_tracks_file_path_and_replacement() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.gguf");
    let b = dir.path().join("b.gguf");
    fs::write(&a, b"first").unwrap();
    fs::write(&b, b"first").unwrap();
    let before = model_dir(&a).unwrap();
    assert_ne!(before, model_dir(&b).unwrap());
    fs::write(&a, b"second").unwrap();
    assert_ne!(before, model_dir(&a).unwrap());
}

#[test]
fn regression_profile_identity_tracks_every_part_of_a_model() {
    // regression: a profile stayed valid when a later part was replaced.
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("m-00001-of-00002.gguf");
    let second = dir.path().join("m-00002-of-00002.gguf");
    fs::write(&first, b"first").unwrap();
    assert!(model_dir(&first).is_err(), "a part is missing");
    fs::write(&second, b"second").unwrap();
    let before = model_dir(&first).unwrap();
    assert_eq!(before, model_dir(&first).unwrap());
    fs::write(&second, b"another second").unwrap();
    assert_ne!(before, model_dir(&first).unwrap());
    // The profiles saved for models of one file keep their names.
    assert_eq!(model_stamp(&second).unwrap(), file_stamp(&second).unwrap());
}

#[test]
fn regression_publish_preserves_an_existing_temporary_file_and_the_previous_profile() {
    let dir = tempfile::tempdir().unwrap();
    let temporary = dir.path().join("profile.tmp");
    let target = dir.path().join("profile.json");
    fs::write(&temporary, b"owned by another writer").unwrap();
    fs::write(&target, b"old").unwrap();
    assert_eq!(bf_home::replace_file(&temporary, &target, b"new").unwrap_err().kind(), std::io::ErrorKind::AlreadyExists);
    assert_eq!(fs::read(&temporary).unwrap(), b"owned by another writer");
    assert_eq!(fs::read(&target).unwrap(), b"old");
    let own = dir.path().join("own.tmp");
    assert!(bf_home::replace_file(&own, dir.path(), b"new").is_err());
    assert!(!own.exists(), "a failed rename left a temporary file");
    bf_home::replace_file(&own, &target, b"new").unwrap();
    assert_eq!(fs::read(&target).unwrap(), b"new");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(target.metadata().unwrap().permissions().mode() & 0o077, 0);
        std::os::unix::fs::symlink(&temporary, &own).unwrap();
        assert!(bf_home::replace_file(&own, &target, b"overwrite").is_err());
        assert!(own.is_symlink());
        assert_eq!(fs::read(&temporary).unwrap(), b"owned by another writer");
    }
}

#[test]
fn regression_a_build_that_tunes_without_bfi_backend_runs_auto_on_the_cpu() {
    // CI runs this with the release build's `webgpu` feature too.
    if AUTO_IS_CPU {
        assert_eq!(bfi_core::select_backend_from(None).unwrap().name(), "cpu");
    }
}

#[test]
fn regression_calibration_is_for_the_cpu_and_not_for_a_measured_choice() {
    assert!(always_cpu("cpu") && always_cpu(" CPU "));
    assert_eq!((always_cpu(""), always_cpu("auto")), (AUTO_IS_CPU, AUTO_IS_CPU));
    for other in ["fastest", "Fastest", "gpu", "vulkan"] {
        assert!(!always_cpu(other), "{other}");
    }
}

#[test]
fn regression_the_refusal_names_every_variable_that_causes_it() {
    // regression: with BFI_BACKEND=gpu it named only the thread variables.
    let refusal = requirements();
    for name in ["BFI_BACKEND", "BFI_THREADS", "RAYON_NUM_THREADS"] {
        assert!(refusal.contains(name), "{refusal}");
    }
    assert_eq!(refusal.contains("unset"), AUTO_IS_CPU, "{refusal}");
}

#[test]
fn regression_explicit_threads_override_the_calibrated_hint() {
    // Isolate the process-wide rayon pool and leave the test runner's environment alone.
    const EXPECTED: &str = "BFI_TEST_TUNE_EXPECTED_THREADS";
    if let Ok(expected) = env::var(EXPECTED) {
        assert_eq!(bfi_core::init_global_pool_with_hint(Some(1)), expected.parse::<usize>().unwrap());
        println!("thread override checked");
        return;
    }
    for expected in [2, 3] {
        let mut child = Command::new(env::current_exe().unwrap());
        child.args(["--exact", "tune::tests::regression_explicit_threads_override_the_calibrated_hint", "--nocapture"])
            .env(EXPECTED, expected.to_string()).env("RAYON_NUM_THREADS", "3").env_remove("BFI_THREADS");
        if expected == 2 {
            child.env("BFI_THREADS", "2");
        }
        let out = child.output().unwrap();
        assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("thread override checked"), "{out:?}");
    }
}
