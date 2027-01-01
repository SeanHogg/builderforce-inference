//! Why a pull or a removal failed, for a caller that answers each reason in its own way (the
//! server's status codes). What is not one of these, as a disk that cannot be written, stays
//! an untyped error.

use std::fmt;

/// The reason, with the whole message in it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreError {
    /// No model of that name, in the store or in the repo.
    NotFound(String),
    /// Several models have the name.
    Ambiguous(String),
    /// Another pull of the file is running.
    Busy(String),
    /// The disk has not the room for the download.
    NoRoom(String),
    /// The Hub did not answer, refused, or sent something else than the file.
    Upstream(String),
    /// The caller stopped the pull.
    Cancelled(String),
}

impl StoreError {
    /// The reason in `error`, whatever context was put around it.
    pub fn in_chain(error: &anyhow::Error) -> Option<&Self> {
        error.chain().find_map(|cause| cause.downcast_ref())
    }
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(message)
            | Self::Ambiguous(message)
            | Self::Busy(message)
            | Self::NoRoom(message)
            | Self::Upstream(message)
            | Self::Cancelled(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for StoreError {}

#[cfg(test)]
mod tests {
    use anyhow::{anyhow, Context};

    use super::*;

    #[test]
    fn a_reason_is_its_message_and_is_found_under_any_context() {
        let reason = StoreError::Busy("another pull is running".into());
        let failed: anyhow::Result<()> = Err(reason.clone().into());
        let error = failed.context("pull m.gguf").context("bfi pull").unwrap_err();
        assert_eq!(StoreError::in_chain(&error), Some(&reason));
        assert_eq!(format!("{error:#}"), "bfi pull: pull m.gguf: another pull is running");
        assert_eq!(StoreError::in_chain(&anyhow!("disk failure")), None);
    }
}
