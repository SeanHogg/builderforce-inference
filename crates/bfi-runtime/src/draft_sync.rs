//! What every draft model of speculative decoding shares, wherever it runs (the native
//! [`crate::Engine`] and `bfi-engine`'s browser/Node speculator): the vocabulary check
//! that refuses a draft whose token ids mean something else, and the resync point that
//! lets one draft sequence follow the target across decode steps and turns.

use crate::tokenize::Tokenizer;

/// `Ok` when a draft with `draft_vocab` logits per row and tokenizer `draft` uses the
/// target's vocabulary: the same size and the same pieces for the same ids (a drafted
/// id is verified as the target's own token id). `Err` says how they differ.
pub fn check_draft_vocab(
    target: &Tokenizer,
    target_vocab: usize,
    draft: &Tokenizer,
    draft_vocab: usize,
) -> Result<(), String> {
    if draft_vocab != target_vocab {
        return Err(format!(
            "the draft model's vocabulary has {draft_vocab} tokens, the target's {target_vocab}"
        ));
    }
    if !target.same_vocab(draft) {
        return Err("the draft model's tokenizer maps token ids to different pieces than the target's".into());
    }
    Ok(())
}

/// How many of the `held` tokens a draft keeps to follow `ctx`: their common prefix,
/// one less when `ctx` ends inside `held` (the logits the draft holds belong to the
/// longer sequence, so the last kept token must be forwarded again). The draft rewinds
/// to this length and forwards `ctx[keep..]`.
pub fn resync_keep(held: &[u32], ctx: &[u32]) -> usize {
    let keep = held.iter().zip(ctx).take_while(|(a, b)| a == b).count();
    if keep == ctx.len() && keep < held.len() {
        keep.saturating_sub(1)
    } else {
        keep
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(pieces: &[&str]) -> Tokenizer {
        Tokenizer::from_parts(pieces.iter().map(|s| s.to_string()).collect(), Vec::new())
    }

    #[test]
    fn draft_vocab_must_match_in_size_and_pieces() {
        let t = tok(&["a", "b", "c"]);
        assert_eq!(check_draft_vocab(&t, 3, &tok(&["a", "b", "c"]), 3), Ok(()));
        let size = check_draft_vocab(&t, 3, &t, 4).unwrap_err();
        assert_eq!(size, "the draft model's vocabulary has 4 tokens, the target's 3");
        let pieces = check_draft_vocab(&t, 3, &tok(&["a", "x", "c"]), 3).unwrap_err();
        assert!(pieces.contains("different pieces"), "{pieces}");
    }

    #[test]
    fn resync_keeps_the_common_prefix() {
        assert_eq!(resync_keep(&[], &[1, 2]), 0, "an empty draft forwards everything");
        assert_eq!(resync_keep(&[1, 2], &[1, 2, 3]), 2, "a draft behind the target only feeds the rest");
        assert_eq!(resync_keep(&[1, 2, 9], &[1, 2, 3]), 2, "a rejected proposal is dropped");
        assert_eq!(resync_keep(&[1, 2], &[1, 2]), 2, "an exact match keeps everything");
    }

    #[test]
    fn regression_resync_refeeds_the_last_token_when_ctx_ends_inside_held() {
        // The draft's logits follow token 3, not token 2: recompute token 2's.
        assert_eq!(resync_keep(&[1, 2, 3], &[1, 2]), 1);
        assert_eq!(resync_keep(&[1, 2, 3], &[]), 0);
    }
}
