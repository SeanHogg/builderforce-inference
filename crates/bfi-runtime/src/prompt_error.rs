//! Why a prompt cannot be run, when the prompt is what must change: found in an `anyhow`
//! chain with `downcast_ref`, so a server answers it with a 4xx. Any other error of the
//! engine (a model file that does not hold together too) is not the request's fault.

#[derive(Debug, thiserror::Error)]
pub enum PromptError {
    /// More tokens than the loaded context holds.
    #[error("context_exceeded: prompt is {tokens} tokens; the loaded context is {n_ctx}")]
    OverContext { tokens: usize, n_ctx: usize },
    /// This model cannot tokenize the text: its vocabulary has no token for a part of it, or
    /// it is too long. Of the text, the message has at most the one byte.
    #[error(transparent)]
    Tokenize(anyhow::Error),
}
