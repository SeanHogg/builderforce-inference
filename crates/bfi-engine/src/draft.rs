//! The speculative-decoding draft model a `load` may bring along: a small model that
//! shares the target's tokenizer and proposes tokens the target then verifies (see
//! [`crate::chat`]'s `speculative`).
//!
//! The draft is requested as `draftModel: { chunks, totalBytes }` — the SAME source shape
//! the primary model load takes. Its GGUF bytes follow the primary's on the same
//! [`crate::ByteSource`] (the source ends once after each model), so a host streams two
//! files through one pipe. A draft whose vocabulary is not the target's is refused with a
//! typed `draft_vocab_mismatch:` error and the engine keeps running non-speculatively.

use bfi_runtime::Tokenizer;
use serde_json::{json, Value};

use crate::errors::{error, EngineError, Kind};
use crate::runner::Runner;

/// `draftModel` as the engine sees it: how big the draft's GGUF is (its bytes arrive on
/// the load's source right after the primary's).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftSpec {
    pub total_bytes: f64,
}

impl DraftSpec {
    /// From a `load` options object: `draftModel.totalBytes` must be a positive number.
    pub fn from_options(opts: Option<&Value>) -> Option<Self> {
        let total = opts?.get("draftModel")?.get("totalBytes")?.as_f64()?;
        (total.is_finite() && total > 0.0).then_some(Self { total_bytes: total })
    }
}

/// The loaded draft model, held beside the target.
pub struct Draft {
    pub model: Runner,
}

/// What `load` reports of a requested draft (`BfiModelInfo.draftModel`).
#[derive(Debug, Clone, PartialEq)]
pub enum DraftStatus {
    Ready { arch: &'static str, params: u64 },
    /// Not used: a vocabulary mismatch or a draft stream that failed to load.
    Refused(EngineError),
}

impl DraftStatus {
    pub fn to_json(&self) -> Value {
        match self {
            Self::Ready { arch, params } => json!({ "loaded": true, "arch": arch, "params": params }),
            Self::Refused(e) => json!({ "loaded": false, "refused": e.to_string() }),
        }
    }
}

/// `Ok` when `draft` uses the target's vocabulary: the same size and the same pieces for
/// the same ids (a draft token is verified as the target's own token id).
pub fn check_vocab(
    target: (&Tokenizer, &Runner),
    draft: (&Tokenizer, &Runner),
) -> Result<(), EngineError> {
    let ((t_tok, t_model), (d_tok, d_model)) = (target, draft);
    if t_model.n_vocab() != d_model.n_vocab() {
        return Err(error(
            Kind::DraftMismatch,
            format!(
                "the draft model's vocabulary has {} tokens, the target's {}",
                d_model.n_vocab(),
                t_model.n_vocab()
            ),
        ));
    }
    if !t_tok.same_vocab(d_tok) {
        return Err(error(
            Kind::DraftMismatch,
            "the draft model's tokenizer maps token ids to different pieces than the target's",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_draft_spec_parses_total_bytes_from_the_options() {
        let spec = |v: Value| DraftSpec::from_options(Some(&json!({ "draftModel": v })));
        assert_eq!(spec(json!({ "totalBytes": 4096 })), Some(DraftSpec { total_bytes: 4096.0 }));
        assert_eq!(spec(json!({ "totalBytes": 0 })), None, "an empty draft is no draft");
        assert_eq!(spec(json!({ "totalBytes": -5 })), None);
        assert_eq!(spec(json!({ "totalBytes": "big" })), None);
        assert_eq!(spec(json!({})), None);
        assert_eq!(spec(json!(null)), None);
        assert_eq!(DraftSpec::from_options(Some(&json!({ "kvDtype": "f32" }))), None, "absent = no draft");
        assert_eq!(DraftSpec::from_options(None), None);
    }

    #[test]
    fn draft_status_reports_ready_and_refused() {
        let ready = DraftStatus::Ready { arch: "toy", params: 7 };
        assert_eq!(ready.to_json(), json!({ "loaded": true, "arch": "toy", "params": 7 }));
        let refused = DraftStatus::Refused(error(Kind::DraftMismatch, "x"));
        assert_eq!(refused.to_json(), json!({ "loaded": false, "refused": "draft_vocab_mismatch: x" }));
    }
}
