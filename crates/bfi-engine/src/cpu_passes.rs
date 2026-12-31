//! How many tokens of a prompt one pass on the CPU computes, and the memory a long one takes: what
//! the load left free, then what experts that are read from disk can lend.

use std::iter::successors;
use std::sync::Arc;

use bfi_models::ExpertStats;

use crate::experts::Left;
use crate::runner::CPU_PREFILL_YIELD_TOKENS;

/// The tokens of a pass over a prompt when the experts are read from disk. A pass reads each
/// expert it needs once, however many of its tokens use it, so a prompt in passes of 4 reads most
/// of the file again for every 4 tokens. A stop does not wait for the end of such a pass
/// ([`bfi_models::Session::stop_when`]). The length is not measured.
const PAGED_PROMPT_TOKENS: usize = 2_048;

/// The same when all of them are in memory. In a pass of 4 tokens most experts get one row, and
/// the kernels for several rows at once have nothing to do. The length is not measured. A browser
/// sees an abort only between two passes, so there they stay short.
const RESIDENT_PROMPT_TOKENS: usize = if cfg!(target_arch = "wasm32") { CPU_PREFILL_YIELD_TOKENS } else { 512 };

/// The longest group of `most` tokens, half of it, and so on, that `fits`: the default one when
/// no longer one does.
pub(crate) fn longest_group(most: usize, fits: impl Fn(usize) -> bool) -> usize {
    successors(Some(most), |tokens| Some(tokens / 2))
        .take_while(|&tokens| tokens > CPU_PREFILL_YIELD_TOKENS)
        .find(|&tokens| fits(tokens))
        .unwrap_or(CPU_PREFILL_YIELD_TOKENS)
}

/// The passes of one loaded model.
pub struct CpuPasses {
    group: usize,
    long: Option<LongPasses>,
}

/// The passes of a model with experts, which may be longer than the load counted.
pub(crate) struct LongPasses {
    /// The experts that are read from disk, which lend a pass memory. Those in memory have none
    /// to lend.
    lender: Option<Arc<ExpertStats>>,
    /// What the model leaves to a draft.
    left: Left,
    /// What it leaves to a long pass, with a draft beside it.
    left_to_passes: Left,
    /// What a draft model took of `left` and of the experts' budget.
    draft: u64,
    /// The bytes a pass holds for each of its tokens.
    per_token: u64,
    /// The tokens of the longest pass that the load counted.
    counted: usize,
}

impl LongPasses {
    /// `lender` are the experts that are read from disk, if they are. `left` is what the model
    /// leaves to a draft, and to a long pass.
    pub(crate) fn new(lender: Option<Arc<ExpertStats>>, left: (Left, Left), per_token: u64, counted: usize) -> Self {
        let (left, left_to_passes) = left;
        Self { lender, left, left_to_passes, draft: 0, per_token, counted }
    }

    /// What a pass of `tokens` takes that the load did not count.
    fn uncounted(&self, tokens: usize) -> u64 {
        self.per_token.saturating_mul(tokens.saturating_sub(self.counted) as u64)
    }

    /// The longest group whose pass has room in what is left and what the experts can give up.
    fn group(&self) -> usize {
        let (most, spare) = match &self.lender {
            Some(experts) => (PAGED_PROMPT_TOKENS, experts.spare_bytes()),
            None => (RESIDENT_PROMPT_TOKENS, 0),
        };
        let room = self.left_to_passes.most(spare).saturating_sub(self.draft);
        longest_group(most, |tokens| self.uncounted(tokens) <= room)
    }

    /// Have the experts give up what a draft and a pass of `tokens` need of their budget.
    fn leave_room(&self, tokens: usize) {
        let Some(experts) = &self.lender else { return };
        experts.give_up(match self.uncounted(tokens) {
            0 => self.left.missing(self.draft),
            more => self.left_to_passes.missing(self.draft.saturating_add(more)),
        });
    }
}

/// Groups of so many tokens, of a model whose memory the load counted in full.
impl From<usize> for CpuPasses {
    fn from(group: usize) -> Self {
        Self { group, long: None }
    }
}

impl From<LongPasses> for CpuPasses {
    fn from(long: LongPasses) -> Self {
        Self { group: long.group(), long: Some(long) }
    }
}

impl CpuPasses {
    pub(crate) fn group(&self) -> usize {
        self.group
    }

    /// A model without experts whose groups are longer than the default. The rule for its first
    /// K/V rows was measured on those only, and needs a group that ends where these rows do, which
    /// one of 512 tokens does not.
    pub(crate) fn is_measured_tier(&self) -> bool {
        self.long.is_none() && self.group > CPU_PREFILL_YIELD_TOKENS
    }

    /// Run `pass`, which computes `tokens` tokens, with room for it. The experts have their memory
    /// back when it ends, however it ends.
    pub(crate) fn run<T>(&self, tokens: usize, pass: impl FnOnce() -> T) -> T {
        let Some(long) = &self.long else { return pass() };
        long.leave_room(tokens);
        let done = pass();
        long.leave_room(0);
        done
    }

    /// A draft model that takes `bytes` stays beside this one.
    pub(crate) fn leave_to_draft(&mut self, bytes: u64) {
        if let Some(long) = &mut self.long {
            long.draft = bytes;
            long.leave_room(0);
            self.group = long.group();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Passes of 10 bytes a token, 4 tokens of them counted, with `free` bytes left, for experts
    /// that can give up nothing.
    fn with(free: u64) -> LongPasses {
        let experts = Arc::new(ExpertStats::new(1000, 1));
        LongPasses { lender: Some(experts), ..resident(free) }
    }

    /// The same for experts in memory.
    fn resident(free: u64) -> LongPasses {
        LongPasses::new(None, (Left::of(u64::MAX, u64::MAX), Left::of(free, u64::MAX)), 10, 4)
    }

    /// What a pass of `tokens` takes beyond the counted one.
    fn bytes(tokens: u64) -> u64 {
        (tokens - 4) * 10
    }

    #[test]
    fn regression_a_prompt_group_beside_paged_experts_shrinks_to_the_memory_there_is() {
        for (free, group) in [(u64::MAX, 2048), (bytes(2048), 2048), (bytes(2048) - 1, 1024), (bytes(8), 8), (bytes(8) - 1, 4), (0, 4)] {
            assert_eq!(with(free).group(), group, "{free} bytes");
        }
        let limited = LongPasses { left_to_passes: Left::of(u64::MAX, bytes(16)), ..with(0) };
        assert_eq!(limited.group(), 16, "the host's limit holds for a pass too");
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn regression_a_prompt_group_of_resident_experts_is_long_and_shrinks_to_the_memory_there_is() {
        // regression: it was 4 whatever there was, and most experts then compute one row at a time.
        for (free, group) in [(u64::MAX, 512), (bytes(512), 512), (bytes(512) - 1, 256), (bytes(8), 8), (bytes(8) - 1, 4), (0, 4)] {
            assert_eq!(resident(free).group(), group, "{free} bytes");
        }
        let limited = LongPasses { left_to_passes: Left::of(u64::MAX, bytes(16)), ..resident(0) };
        assert_eq!(limited.group(), 16, "they lend nothing, and the host's limit holds");
        let mut passes = CpuPasses::from(resident(bytes(512)));
        passes.leave_to_draft(1);
        assert_eq!((passes.group(), passes.is_measured_tier(), passes.run(256, || 7)), (256, false, 7), "a draft goes first");
    }

    #[test]
    fn regression_a_draft_goes_before_long_prompt_groups() {
        let mut passes = CpuPasses::from(with(2044 * 10));
        assert_eq!(passes.group(), 2048);
        passes.leave_to_draft(1);
        assert_eq!(passes.group(), 1024);
        assert!(!passes.is_measured_tier());
    }

    #[test]
    fn other_models_keep_their_groups() {
        for (group, measured) in [(4, false), (32, true)] {
            let mut passes = CpuPasses::from(group);
            passes.leave_to_draft(u64::MAX);
            assert_eq!((passes.group(), passes.is_measured_tier(), passes.run(9, || 7)), (group, measured, 7));
        }
    }
}
