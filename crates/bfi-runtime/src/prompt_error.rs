//! Why a prompt cannot be run, when the prompt is what must change: found in an `anyhow`
//! chain with `downcast_ref`, so a server answers it with a 4xx. Any other error of the
//! engine (a model file that does not hold together too) is not the request's fault.

use crate::chat::TemplateLimits;

#[derive(Debug, thiserror::Error)]
pub enum PromptError {
    /// The loaded context has no room for the prompt and a token of an answer.
    #[error("context_exceeded: prompt is {tokens} tokens; the loaded context is {n_ctx}")]
    OverContext { tokens: usize, n_ctx: usize },
    /// The request's grammar, JSON object or tool choice allows no token of this vocabulary
    /// where the answer stands.
    #[error("constraint_unsatisfiable: no token of this model can continue the answer the request's constraint asks for")]
    Unsatisfiable,
    /// The model's chat template ran past what a render may cost: the conversation is far
    /// over any context, or the template does not end.
    #[error("template_limit: the model's chat template needs more than {} instructions or {} bytes for this conversation", .0.instructions, .0.bytes)]
    Template(TemplateLimits),
    /// The model's chat template refuses the conversation (`raise_exception`), for the reason
    /// it gives: turns that do not alternate, a role it does not know.
    #[error("prompt_refused: the model's chat template refuses this conversation: {0}")]
    Refused(String),
    /// This model cannot tokenize the text: its vocabulary has no token for a part of it, or
    /// it is too long. Of the text, the message has at most the one byte.
    #[error(transparent)]
    Tokenize(anyhow::Error),
}
