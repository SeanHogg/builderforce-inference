//! `bfi fit` — PRD §5.7 memory estimate from a GGUF header.
//!
//! Math lives in `bfi_runtime::FitReport::from_header`. This module keeps the
//! CLI JSON shape, local/remote header fetch (HTTP Range, no weights), and
//! human/JSON printers.

use std::collections::HashMap;
use std::io;
use std::path::Path;

use anyhow::{Context, Result};
use bfi_gguf::{ModelHeader, HEADER_HINT_BYTES};
use bfi_runtime::{FitReport, FitShape};
use serde::Serialize;

use crate::hf::{self, looks_like_path, parse_spec, RemoteFile};
use crate::store::format_bytes;

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FitJson {
    pub fits: bool,
    pub need_bytes: u64,
    pub budget_bytes: u64,
    pub device: String,
    pub max_ctx_that_fits: usize,
    pub breakdown: FitBreakdownJson,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FitBreakdownJson {
    pub weights: u64,
    pub kv: u64,
    pub state: u64,
    pub activations: u64,
    pub overhead: u64,
    /// A speculative draft model's weights, KV and state (`--draft-model`); absent
    /// from the JSON without one.
    #[serde(skip_serializing_if = "is_zero")]
    pub draft: u64,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// Map the runtime §5.7 report onto the CLI JSON object.
pub fn fit_from_header(
    header: &ModelHeader,
    ctx: usize,
    budget_bytes: u64,
    device: &str,
) -> Result<FitJson> {
    let report = FitReport::from_header(header, ctx, budget_bytes, device)?;
    Ok(FitJson {
        fits: report.fits,
        need_bytes: report.need_bytes,
        budget_bytes: report.budget_bytes,
        device: report.device,
        max_ctx_that_fits: report.max_ctx_that_fits,
        breakdown: FitBreakdownJson {
            weights: report.breakdown.weights,
            kv: report.breakdown.kv_cache,
            state: report.breakdown.recurrent_state,
            activations: report.breakdown.activations,
            overhead: report.breakdown.overhead,
            draft: 0,
        },
    })
}

/// [`fit_from_header`] with a speculative draft model resident beside the target: its
/// weights and KV are added, the KV at the context the engine gives it (the smaller of
/// its own trained context and the target's); activations and overhead are shared, one
/// pass at a time. A draft with recurrent state is refused, as the engine refuses it.
pub fn fit_with_draft(
    target: &ModelHeader,
    draft: &ModelHeader,
    ctx: usize,
    budget_bytes: u64,
    device: &str,
) -> Result<FitJson> {
    let trained = draft.arch_u64("context_length").map_or(usize::MAX, |n| n as usize);
    let (target_shape, draft_shape) = (FitShape::from_header(target, ctx)?, FitShape::from_header(draft, 1)?);
    let draft_at = |c: usize| {
        let b = FitShape { n_ctx: c.min(trained).max(1), ..draft_shape }.breakdown();
        b.weights.saturating_add(b.kv_cache)
    };
    anyhow::ensure!(
        draft_shape.recurrent_bytes() == 0,
        "draft architecture '{}' has recurrent state and cannot roll back a rejected draft",
        draft.architecture().unwrap_or("?")
    );
    let need_at = |c: usize| FitShape { n_ctx: c, ..target_shape }.rss_bytes().saturating_add(draft_at(c));
    let mut out = fit_from_header(target, ctx, budget_bytes, device)?;
    out.breakdown.draft = draft_at(ctx);
    out.need_bytes = out.need_bytes.saturating_add(out.breakdown.draft);
    out.fits = out.need_bytes <= budget_bytes;
    // The largest context both fit at: never past the target's own, and need grows with ctx.
    let (mut lo, mut hi) = (0usize, out.max_ctx_that_fits);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if need_at(mid) <= budget_bytes {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    out.max_ctx_that_fits = lo;
    Ok(out)
}

pub fn cpu_budget_bytes() -> u64 {
    bfi_core::memory_budget_bytes()
}

/// What an estimate is for: host memory ([`cpu_budget_bytes`]), whatever device a load or
/// a running server uses.
pub const ESTIMATE_DEVICE: &str = "cpu";

/// Read only the GGUF header of a local file, whatever its size (not the weights).
pub fn header_from_local(path: &Path) -> Result<ModelHeader> {
    ModelHeader::open(path).with_context(|| format!("GGUF header {}", path.display()))
}

/// The header alone, by HTTP ranges of [`HEADER_HINT_BYTES`], so fit works before `pull`. It
/// is that of all `files`, one model's ([`hf::resolve_remote`]).
pub fn header_from_remote(files: &[RemoteFile]) -> Result<ModelHeader> {
    let read = |file: &RemoteFile| ModelHeader::from_reader(hf::ranged_reader(&file.url, file.size, HEADER_HINT_BYTES));
    let first = files.first().context("the model has no files")?;
    let by_path: HashMap<&Path, &RemoteFile> = files.iter().map(|file| (Path::new(&file.path), file)).collect();
    let part = |path: &Path| match by_path.get(path) {
        Some(file) => read(file),
        None => Err(io::Error::from(io::ErrorKind::NotFound).into()),
    };
    read(first)
        .and_then(|header| header.with_parts(Path::new(&first.path), part))
        .with_context(|| format!("GGUF header from {}", first.url))
}

pub fn resolve_header(model: &str) -> Result<ModelHeader> {
    if looks_like_path(model) {
        return header_from_local(Path::new(model));
    }
    let aliases = bfi_runtime::reported_aliases();
    let local = bfi_runtime::model_path_with(model, &aliases);
    if local.exists() {
        return header_from_local(&local);
    }
    let spec = parse_spec(model, &aliases);
    if looks_like_path(&spec.repo) {
        return header_from_local(Path::new(&spec.repo));
    }
    header_from_remote(&hf::resolve_remote(&spec)?)
}

pub fn print_fit(report: &FitJson, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(report)?);
        return Ok(());
    }
    println!(
        "fits:           {}",
        if report.fits { "yes" } else { "no" }
    );
    println!("need:           {}", format_bytes(report.need_bytes));
    println!("budget:         {}", format_bytes(report.budget_bytes));
    println!("device:         {}", report.device);
    println!("max ctx:        {}", report.max_ctx_that_fits);
    println!("  weights:      {}", format_bytes(report.breakdown.weights));
    println!("  kv:           {}", format_bytes(report.breakdown.kv));
    println!("  state:        {}", format_bytes(report.breakdown.state));
    println!(
        "  activations:  {}",
        format_bytes(report.breakdown.activations)
    );
    println!("  overhead:     {}", format_bytes(report.breakdown.overhead));
    if report.breakdown.draft > 0 {
        println!("  draft model:  {}", format_bytes(report.breakdown.draft));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
