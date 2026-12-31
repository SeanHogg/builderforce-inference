//! Extra room for a larger CPU prompt pass, after the model already fits.
//! No change to model admission, context planning or the browser's yield cadence.
use bfi_core::DType;
use bfi_gguf::{ModelHeader, TYPE_Q4_K};
use bfi_models::{step_memory, StepMemory, QWEN3_ARCH};

use crate::cpu_passes::longest_group;
use crate::runner::SMALL_QWEN_MAX;
use super::{LoadOptions, CPU_PREFILL_YIELD_TOKENS as DEFAULT};

pub(super) fn plan(header: &ModelHeader, opts: &LoadOptions, kv: DType, ctx: usize, spare: u64) -> usize {
    if cfg!(target_arch = "wasm32") || opts.is_draft || opts.draft_model.is_some()
        || header.architecture() != Some(QWEN3_ARCH)
        || !header.tensors.iter().any(|t| t.ggml_type == TYPE_Q4_K)
    {
        return DEFAULT;
    }
    let Some(width) = header.get_u64("qwen3.embedding_length") else { return DEFAULT };
    let Ok(step) = step_memory(header, kv) else { return DEFAULT };
    let room = spare.saturating_sub(opts.prefix_cache_bytes() as u64);
    fitting_group(step, width, ctx as u64, room)
}

// StepMemory excludes the prompt's input hidden rows. Budget them too, and the
// packed-cache copy at the full served context, even for the first short prompt.
fn fitting_group(step: StepMemory, width: u64, ctx: u64, room: u64) -> usize {
    let row = width.saturating_mul(4);
    longest_group(32, |n| {
        let bytes = step.bytes(n as u64, ctx).saturating_add(row.saturating_mul(n as u64));
        bytes != u64::MAX && bytes <= room
    })
}

/// Bound synchronous work between abort polls more tightly for larger models.
/// Use the measured group or the original four-token path. An intermediate
/// group may fit the memory budget without meeting the decode-time bound.
pub(super) fn choose(params: u64, fitting: usize) -> usize {
    let target = match params {
        1..=SMALL_QWEN_MAX => 32,
        1_000_000_001..=2_000_000_000 => 16,
        2_000_000_001..=5_000_000_000 => 8,
        _ => DEFAULT,
    };
    if target <= fitting { target } else { DEFAULT }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_groups_charge_hidden_rows_and_cache_copy_before_growing() {
        let step = StepMemory { per_token: 48, fixed: 100, per_position: 4, most_copied: 256 };
        for n in [8, 16, 32] {
            let bytes = 100 + 256 + (48 + 4 * 4) * n;
            assert_eq!(fitting_group(step, 4, 100, bytes), n as usize);
            assert_eq!(fitting_group(step, 4, 100, bytes - 1), n as usize / 2);
        }
        assert_eq!(fitting_group(step, u64::MAX, 100, u64::MAX), DEFAULT);
        assert_eq!(fitting_group(step, 4, 100, 0), DEFAULT);
    }

    #[test]
    fn regression_full_measured_group_or_original_poll_interval() {
        for (params, expected) in [
            (0, [4, 4, 4, 4]),
            (600_000_000, [4, 4, 4, 32]),
            (1_700_000_000, [4, 4, 16, 16]),
            (4_000_000_000, [4, 8, 8, 8]),
            (8_000_000_000, [4, 4, 4, 4]),
        ] {
            assert_eq!([4, 8, 16, 32].map(|n| choose(params, n)), expected, "{params} params");
        }
    }
}
