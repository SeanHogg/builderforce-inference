//! How many tokens of a prompt one pass on the CPU computes, and the memory a long one takes from
//! experts that are read from disk.

use std::iter::successors;
use std::sync::Arc;

use bfi_models::ExpertStats;

use crate::experts::Left;
use crate::runner::CPU_PREFILL_YIELD_TOKENS;

/// The tokens of a pass over a prompt when the experts are read from disk. A pass reads each
/// expert it needs once, however many of its tokens use it, so a prompt in passes of 4 reads most
/// of the file again for every 4 tokens. A stop does not wait for the end of such a pass
/// ([`ExpertStats::stop_when`]). The length is not measured.
const PAGED_PROMPT_TOKENS: usize = 2_048;

/// The passes of one loaded model.
pub struct CpuPasses {
    group: usize,
    paged: Option<PagedPasses>,
}

/// What a pass takes from experts that are read from disk.
pub(crate) struct PagedPasses {
    stats: Arc<ExpertStats>,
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

impl PagedPasses {
    /// `left` is what the model leaves to a draft, and to a long pass.
    pub(crate) fn new(stats: Arc<ExpertStats>, left: (Left, Left), per_token: u64, counted: usize) -> Self {
        let (left, left_to_passes) = left;
        Self { stats, left, left_to_passes, draft: 0, per_token, counted }
    }

    /// What a pass of `tokens` takes that the load did not count.
    fn uncounted(&self, tokens: usize) -> u64 {
        self.per_token.saturating_mul(tokens.saturating_sub(self.counted) as u64)
    }

    /// The longest group whose pass has room in what is left and what the experts can give up.
    fn group(&self) -> usize {
        let room = self.left_to_passes.most(self.stats.spare_bytes()).saturating_sub(self.draft);
        successors(Some(PAGED_PROMPT_TOKENS), |tokens| Some(tokens / 2))
            .take_while(|&tokens| tokens > CPU_PREFILL_YIELD_TOKENS)
            .find(|&tokens| self.uncounted(tokens) <= room)
            .unwrap_or(CPU_PREFILL_YIELD_TOKENS)
    }

    /// Have the experts give up what a draft and a pass of `tokens` need of their budget.
    fn leave_room(&self, tokens: usize) {
        self.stats.give_up(match self.uncounted(tokens) {
            0 => self.left.missing(self.draft),
            more => self.left_to_passes.missing(self.draft.saturating_add(more)),
        });
    }
}

/// Groups of so many tokens, of a model whose memory the load counted in full.
impl From<usize> for CpuPasses {
    fn from(group: usize) -> Self {
        Self { group, paged: None }
    }
}

impl From<PagedPasses> for CpuPasses {
    fn from(paged: PagedPasses) -> Self {
        Self { group: paged.group(), paged: Some(paged) }
    }
}

impl CpuPasses {
    pub(crate) fn group(&self) -> usize {
        self.group
    }

    /// A model without paged experts whose groups are longer than the default.
    pub(crate) fn is_measured_tier(&self) -> bool {
        self.paged.is_none() && self.group > CPU_PREFILL_YIELD_TOKENS
    }

    /// Run `pass`, which computes `tokens` tokens, with room for it. The experts have their memory
    /// back when it ends, however it ends.
    pub(crate) fn run<T>(&self, tokens: usize, pass: impl FnOnce() -> T) -> T {
        let Some(paged) = &self.paged else { return pass() };
        paged.leave_room(tokens);
        let done = pass();
        paged.leave_room(0);
        done
    }

    /// A draft model that takes `bytes` stays beside this one.
    pub(crate) fn leave_to_draft(&mut self, bytes: u64) {
        if let Some(paged) = &mut self.paged {
            paged.draft = bytes;
            paged.leave_room(0);
            self.group = paged.group();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Passes of 10 bytes a token, 4 tokens of them counted, with `free` bytes left, for experts
    /// that can give up nothing.
    fn with(free: u64) -> PagedPasses {
        PagedPasses::new(Arc::new(ExpertStats::new(1000, 1)), (Left::of(u64::MAX, u64::MAX), Left::of(free, u64::MAX)), 10, 4)
    }

    #[test]
    fn regression_a_prompt_group_beside_paged_experts_shrinks_to_the_memory_there_is() {
        let bytes = |tokens: u64| (tokens - 4) * 10;
        for (free, group) in [(u64::MAX, 2048), (bytes(2048), 2048), (bytes(2048) - 1, 1024), (bytes(8), 8), (bytes(8) - 1, 4), (0, 4)] {
            assert_eq!(with(free).group(), group, "{free} bytes");
        }
        let limited = PagedPasses { left_to_passes: Left::of(u64::MAX, bytes(16)), ..with(0) };
        assert_eq!(limited.group(), 16, "the host's limit holds for a pass too");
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
