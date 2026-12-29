//! Opt-in local CPU calibration. Each trial has its own process and fresh thread pool.
//! A run trusts only the observations, never a thread count supplied by a cache file.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sysinfo::{CpuRefreshKind, System};

use crate::cli::EngineFlags;
use crate::store::{resolve_local_model, LocalModel};

const PP: usize = 128;
const TG: usize = 64;
const ROUNDS: usize = 3;

#[derive(Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
struct Sample {
    threads: usize,
    device: String,
    output_hash: String,
    cache_hit: bool,
    pp_prompt_tokens: usize,
    completion_tokens: usize,
    pp_tokens_per_sec: f64,
    tg_tokens_per_sec: f64,
    first_token_ms: f64,
    resident_bytes: u64,
}

impl Sample {
    fn valid(&self, threads: usize, reference: &Self) -> bool {
        self.threads == threads && self.device == "cpu" && !self.cache_hit
            && self.pp_prompt_tokens >= PP && self.pp_prompt_tokens == reference.pp_prompt_tokens
            && self.completion_tokens == TG && self.resident_bytes > 0
            && self.output_hash.len() == 64 && self.output_hash.bytes().all(|b| b.is_ascii_hexdigit())
            && self.output_hash == reference.output_hash
            && [self.pp_tokens_per_sec, self.tg_tokens_per_sec, self.first_token_ms]
                .into_iter().all(|v| v.is_finite() && v > 0.0)
    }
}

/// Rotate the starting count so each count runs first, middle and last on a three-way trial.
fn schedule(default: usize) -> Vec<usize> {
    let mut counts = vec![default, default.div_ceil(2), 1];
    counts.dedup();
    let mut order = Vec::new();
    for _ in 0..ROUNDS {
        order.extend_from_slice(&counts);
        counts.rotate_left(1);
    }
    order
}

#[derive(Serialize, Deserialize)]
struct Profile {
    key: String,
    samples: Vec<Sample>,
}

struct Summary {
    decode: [f64; ROUNDS],
    prompt: f64,
    first_ms: f64,
    resident: f64,
}

impl Summary {
    fn qualifies(&self, base: &Self) -> bool {
        self.decode[0] > base.decode[2] && self.decode[1] > 1.05 * base.decode[1]
            && self.prompt >= 0.95 * base.prompt && self.first_ms <= 1.05 * base.first_ms
            && self.resident <= 1.05 * base.resident
    }
}

impl Profile {
    fn summary(&self, threads: usize) -> Summary {
        let sorted = |metric: fn(&Sample) -> f64| {
            let mut samples = self.samples.iter().filter(|s| s.threads == threads);
            let mut values: [f64; ROUNDS] = std::array::from_fn(|_| metric(samples.next().expect("validated schedule")));
            values.sort_by(f64::total_cmp);
            values
        };
        Summary {
            decode: sorted(|s| s.tg_tokens_per_sec),
            prompt: sorted(|s| s.pp_tokens_per_sec)[1],
            first_ms: sorted(|s| s.first_token_ms)[1],
            resident: sorted(|s| s.resident_bytes as f64)[1],
        }
    }

    fn winner(&self, key: &str, default: usize) -> Result<Option<usize>> {
        let order = schedule(default);
        ensure!(self.key == key && self.samples.len() == order.len(), "stale or incomplete calibration");
        for (sample, &threads) in self.samples.iter().zip(&order) {
            ensure!(sample.valid(threads, &self.samples[0]), "invalid trial or different generated text");
        }
        let base = self.summary(default);
        Ok(order[..order.len() / ROUNDS].iter().copied().skip(1)
            .map(|n| (n, self.summary(n)))
            .filter(|(_, stats)| stats.qualifies(&base))
            .max_by(|a, b| a.1.decode[1].total_cmp(&b.1.decode[1]))
            .map(|(n, _)| n))
    }
}

/// Fingerprint local files by canonical path and metadata. Never stream weights at startup.
fn file_stamp(path: &Path) -> Result<String> {
    let path = bf_home::canonicalize(path)?;
    let m = path.metadata()?;
    ensure!(m.is_file(), "expected a regular file");
    Ok(format!("{path:?} {} {:?} {:?}", m.len(), m.modified()?, m.created().ok()))
}

fn identity(model: &Path, exe: &Path) -> Result<(String, usize)> {
    let logical = std::thread::available_parallelism()?.get();
    let physical = System::physical_core_count();
    let default = bfi_core::choose_threads(None, None, physical, logical);
    let mut system = System::new();
    system.refresh_cpu_list(CpuRefreshKind::nothing());
    let cpu = system.cpus().first().context("unknown CPU")?.brand();
    ensure!(!cpu.trim().is_empty(), "unknown CPU");
    let mut hash = Sha256::new();
    hash.update(format!("v1 {cpu:?} {physical:?} {logical} {:?}", bfi_core::simd_level()));
    hash.update(file_stamp(exe)?);
    hash.update(file_stamp(model)?);
    for key in ["BFI_KV_TYPE", "BFI_MLOCK", "BFI_WEIGHT_LAYOUT", "BFI_DECODE_STEP", "BFI_TILE_TOKENS",
                "BFI_GROUP_MIN_TOKENS", "BFI_AMX"] {
        hash.update(format!("{key}={:?}", env::var_os(key)));
    }
    Ok((hex::encode(hash.finalize()), default))
}

fn eligible(model: &LocalModel, flags: &EngineFlags) -> bool {
    let backend = env::var("BFI_BACKEND").unwrap_or_default();
    let auto = backend.trim().is_empty() || backend.trim().eq_ignore_ascii_case("auto");
    let cpu_build = !cfg!(any(feature = "cuda", feature = "rocm", feature = "metal", feature = "vulkan"));
    (backend.trim().eq_ignore_ascii_case("cpu") || (auto && cpu_build))
        && env::var_os("BFI_THREADS").is_none() && env::var_os("RAYON_NUM_THREADS").is_none()
        && model.adapter.is_none() && model.trace_id.is_none()
        && model.path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        && flags.adapter.is_none() && flags.draft_model.is_none() && !flags.spec_lookup && flags.prefix_cache_mb.is_none()
}

fn directory() -> PathBuf {
    bf_home::builderforce_dir().join("cpu-tuning")
}

fn model_dir(model: &Path) -> Result<PathBuf> {
    Ok(directory().join(hex::encode(Sha256::digest(file_stamp(model)?.as_bytes()))))
}

fn saved(model: &Path) -> Result<Option<usize>> {
    let dir = model_dir(model)?;
    if !dir.is_dir() {
        return Ok(None);
    }
    let (key, default) = identity(model, &env::current_exe()?)?;
    let path = dir.join(format!("{key}.json"));
    let meta = path.symlink_metadata()?;
    ensure!(meta.is_file() && meta.len() <= 65536, "invalid calibration file");
    let profile: Profile = serde_json::from_slice(&fs::read(path)?)?;
    profile.winner(&key, default)
}

pub(super) fn init_pool(model: &LocalModel, flags: &EngineFlags) {
    let hint = if directory().is_dir() && eligible(model, flags) {
        saved(&model.path).ok().flatten()
    } else {
        None
    };
    let actual = bfi_core::init_global_pool_with_hint(hint);
    if hint == Some(actual) {
        eprintln!("bfi: using calibrated CPU thread count {actual}");
    }
}

fn trial(exe: &Path, model: &Path, threads: usize) -> Result<Sample> {
    let output = Command::new(exe)
        .arg("bench").arg(model).args(["--pp", &PP.to_string(), "--tg", &TG.to_string(), "--metrics-json"])
        .env("BFI_BACKEND", "cpu").env("BFI_THREADS", threads.to_string()).env("BFI_TUNE_SAMPLE", "1")
        .output()?;
    ensure!(output.status.success(), "bench failed: {}", String::from_utf8_lossy(&output.stderr));
    Ok(serde_json::from_slice(&output.stdout)?)
}

/// Only a successful exclusive open gives this process a temporary file to clean up.
fn publish(temporary: &Path, target: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(temporary)?;
    let written = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    let result = written.and_then(|()| fs::rename(temporary, target));
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

pub(super) fn run(model: &str) -> Result<()> {
    let local = resolve_local_model(model)?;
    ensure!(eligible(&local, &EngineFlags::default()),
        "tune requires a plain local GGUF on CPU without BFI_THREADS or RAYON_NUM_THREADS overrides");
    let path = bf_home::canonicalize(&local.path)?;
    let exe = env::current_exe()?;
    let (key, default) = identity(&path, &exe)?;
    ensure!(default > 1, "only one CPU thread available");
    let mut samples = Vec::new();
    for threads in schedule(default) {
        let s = trial(&exe, &path, threads)?;
        ensure!(s.valid(threads, samples.first().unwrap_or(&s)), "invalid, short or inconsistent trial");
        println!("{threads} threads: prompt {:.2}, decode {:.2} tokens/s, first token {:.2} ms, {} resident bytes",
            s.pp_tokens_per_sec, s.tg_tokens_per_sec, s.first_token_ms, s.resident_bytes);
        samples.push(s);
    }
    ensure!(identity(&path, &exe)?.0 == key, "model, binary or hardware changed during calibration");
    let profile = Profile { key: key.clone(), samples };
    let winner = profile.winner(&key, default)?;
    let dir = model_dir(&path)?;
    fs::create_dir_all(&dir)?;
    let target = dir.join(format!("{key}.json"));
    let temporary = dir.join(format!("{key}.{}.tmp", std::process::id()));
    publish(&temporary, &target, &serde_json::to_vec(&profile)?)?;
    match winner {
        Some(n) => println!("bfi run will use {n} CPU threads for this model"),
        None => println!("No qualifying gain. Keeping the default {default} CPU threads."),
    }
    println!("Observations saved to {}", target.display());
    Ok(())
}

#[cfg(test)]
mod tests;
