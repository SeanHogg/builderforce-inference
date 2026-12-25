//! Why a prompt cannot be run, when the prompt is what must change: found in an `anyhow`
//! chain with `downcast_ref`, so a server answers it with a 4xx. Any other error of the
//! engine (a model file that does not hold together too) is not the request's fault.

#[derive(Debug, thiserror::Error)]
pub enum PromptError {
    /// The loaded context has no room for the prompt and a token of an answer.
    #[error("context_exceeded: prompt is {tokens} tokens; the loaded context is {n_ctx}")]
    OverContext { tokens: usize, n_ctx: usize },
    /// The request's grammar, JSON object or tool choice allows no token of this vocabulary
    /// where the answer stands.
    #[error("constraint_unsatisfiable: no token of this model can continue the answer the request's constraint asks for")]
    Unsatisfiable,
    /// This model cannot tokenize the text: its vocabulary has no token for a part of it, or
    /// it is too long. Of the text, the message has at most the one byte.
    #[error(transparent)]
    Tokenize(anyhow::Error),
}
