//! Embeddings on the loaded engine, and the error a file that is not embedded with gets.

use bfi_runtime::EmbedRefusal;

use super::{run_loaded, ApiError};
use crate::AppState;

/// The error for a failure that is a file bfi does not embed with ([`EmbedRefusal`], however
/// much context wraps it), or `None` for any other failure.
pub(super) fn refusal(e: &anyhow::Error) -> Option<ApiError> {
    EmbedRefusal::in_chain(e).map(|refusal| ApiError::EmbeddingRefused(refusal.to_string()))
}

/// One vector per text, the model's name, the tokens read, and per text how many of its tokens
/// were cut. Stops between texts once the request is dropped.
pub(in crate::handlers) async fn embed_texts(
    state: &AppState,
    model: String,
    texts: Vec<String>,
) -> Result<(String, Vec<Vec<f32>>, usize, Vec<usize>), ApiError> {
    run_loaded(state, &model, move |loaded, gone| {
        let mut vectors = Vec::with_capacity(texts.len());
        let mut cut = Vec::with_capacity(texts.len());
        let mut tokens = 0;
        for t in &texts {
            if gone.is_set() {
                return Err(ApiError::ClientGone);
            }
            let (v, read) = loaded.engine.embed_counted_cut(t)?;
            vectors.push(v);
            cut.push(read.cut);
            tokens += read.ids.len();
        }
        Ok((loaded.name.clone(), vectors, tokens, cut))
    })
    .await
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use bfi_runtime::PromptError;

    use super::*;

    #[test]
    fn regression_an_embedding_refusal_is_a_422_with_the_refusal_as_its_message() {
        let wrapped = anyhow::Error::from(EmbedRefusal::NoEndToken).context("tokenize");
        let error = ApiError::from(wrapped);
        assert!(matches!(error, ApiError::EmbeddingRefused(_)), "{error:?}");
        assert_eq!(error.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(error.message(), EmbedRefusal::NoEndToken.to_string(), "without the context around it");
    }

    #[test]
    fn regression_other_failures_are_not_embedding_refusals() {
        assert!(refusal(&anyhow::Error::from(PromptError::Unsatisfiable)).is_none());
        assert!(refusal(&anyhow::anyhow!("decode failed")).is_none());
    }

    #[test]
    fn regression_prompt_and_other_failures_keep_their_mapping() {
        let prompt = ApiError::from(anyhow::Error::from(PromptError::Unsatisfiable));
        assert!(matches!(prompt, ApiError::BadRequest(_)), "{prompt:?}");
        assert_eq!(prompt.message(), PromptError::Unsatisfiable.to_string());

        let other = ApiError::from(anyhow::anyhow!("decode failed"));
        assert!(matches!(other, ApiError::Generate(_)), "{other:?}");
        assert_eq!(other.message(), "decode failed");
    }
}
