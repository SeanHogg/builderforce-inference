//! `BfiEngine.embed`: one OpenAI `embeddings` request on the loaded model.
//!
//! The vector is the model's own hidden state, by the one recipe in `bfi_models::embed`
//! (the tokens + the end token; the LAST token's state after the output norm; L2). This
//! module owns only the request and response shapes and the loop over the inputs; the
//! forward pass is [`Runner::embed`], so the browser and the native engine pool the same
//! way. It needs a model on the CPU (the GPU-resident engine reads back logits only), so an
//! engine made for embeddings is created with `backend: 'cpu'`; an `auto` engine embeds too
//! while its model runs on the CPU.
//!
//! Request: `{ "input": "text" | ["text", …] }`. Response: the OpenAI `list` of
//! `embedding` objects plus `bfi: { dimensions, pooling, normalised, revision }`, which a
//! host reads to build the store's fingerprint — never a constant of its own.

use bfi_models::{embed_input_ids, EmbedRecipe, EMBED_NORMALISED, EMBED_POOLING, EMBED_RECIPES};
use serde_json::{json, Map, Value};

use crate::errors::{classify, error, EngineError, Kind};
use crate::host::Host;
use crate::loader::Loaded;

/// The longest input fed to the model, end token included. Embedding cost grows with the
/// input and a 1-bit 4B model on a CPU is not fast, so a long text is cut at its tail.
pub const MAX_INPUT_TOKENS: usize = 1024;

/// The request's texts: `input` as one string or a non-empty array of non-empty strings.
pub fn parse_inputs(request_json: &str) -> Result<Vec<String>, EngineError> {
    let invalid = |msg: &str| error(Kind::InvalidRequest, msg);
    let value: Value = serde_json::from_str(request_json).map_err(|e| invalid(&format!("embeddings request is not JSON: {e}")))?;
    let texts: Vec<String> = match value.get("input") {
        Some(Value::String(text)) => vec![text.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| item.as_str().map(str::to_string).ok_or_else(|| invalid("input must be a string or an array of strings")))
            .collect::<Result<_, _>>()?,
        _ => return Err(invalid("input must be a string or an array of strings")),
    };
    if texts.is_empty() {
        return Err(invalid("input is empty"));
    }
    if texts.iter().any(|t| t.is_empty()) {
        return Err(invalid("input holds an empty text"));
    }
    Ok(texts)
}

/// What makes a model's vectors: part of every response's `bfi`.
pub(crate) fn recipe_json(recipe: &EmbedRecipe) -> Value {
    json!({ "revision": recipe.revision, "pooling": EMBED_POOLING, "normalised": EMBED_NORMALISED })
}

/// The same for every model with a recipe of its own, by `EmbedRecipe::model`:
/// `support().embeddingModels`, which is asked before any model is loaded.
pub(crate) fn recipes_json() -> Value {
    EMBED_RECIPES.iter().map(|r| (r.model.to_string(), recipe_json(r))).collect::<Map<_, _>>().into()
}

/// The response JSON for `rows` (one vector per input), made by `recipe`.
pub fn response_json(recipe: &EmbedRecipe, rows: &[Vec<f32>], prompt_tokens: usize) -> Value {
    let mut bfi = recipe_json(recipe);
    bfi["dimensions"] = json!(rows.first().map_or(0, Vec::len));
    json!({
        "object": "list",
        "data": rows.iter().enumerate().map(|(index, embedding)| json!({
            "object": "embedding",
            "index": index,
            "embedding": embedding,
        })).collect::<Vec<_>>(),
        "model": "bfi",
        "usage": { "prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens },
        "bfi": bfi,
    })
}

/// Run one request. `stop` is polled before every input (the host's abort, `unload`, a
/// lost device). Resolves with the response JSON.
pub async fn embed(
    loaded: &mut Loaded,
    request_json: &str,
    host: &impl Host,
    stop: &dyn Fn() -> bool,
) -> Result<String, EngineError> {
    let texts = parse_inputs(request_json)?;
    let cap = MAX_INPUT_TOKENS.min(loaded.model.n_ctx());
    let eos = loaded.tokenizer.eos();
    let mut rows = Vec::with_capacity(texts.len());
    let mut prompt_tokens = 0;
    for text in &texts {
        if stop() {
            return Err(error(Kind::Aborted, ""));
        }
        let ids = loaded
            .tokenizer
            .encode(text, false)
            .map_err(|e| classify(Kind::Engine, &e.context("tokenize")))?;
        let ids = embed_input_ids(&ids, eos, cap);
        prompt_tokens += ids.len();
        rows.push(loaded.model.embed(&ids, host).await?);
    }
    Ok(response_json(loaded.tokenizer.embed_recipe(), &rows, prompt_tokens).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bfi_models::EMBED_RECIPE_REVISION;

    #[test]
    fn a_string_or_an_array_of_strings_is_the_input() {
        assert_eq!(parse_inputs(r#"{"input":"a"}"#).unwrap(), vec!["a"]);
        assert_eq!(parse_inputs(r#"{"input":["a","b"]}"#).unwrap(), vec!["a", "b"]);
    }

    #[test]
    fn a_malformed_input_is_an_invalid_request() {
        for bad in ["not json", "{}", r#"{"input":3}"#, r#"{"input":[]}"#, r#"{"input":["a",3]}"#, r#"{"input":""}"#, r#"{"input":["a",""]}"#] {
            let err = parse_inputs(bad).unwrap_err();
            assert_eq!(err.kind, Kind::InvalidRequest, "{bad}");
            assert!(err.to_string().starts_with("invalid_request: "), "{bad}: {err}");
        }
    }

    #[test]
    fn the_response_names_the_recipe_a_fingerprint_is_built_from() {
        let v = response_json(&EmbedRecipe::GENERAL, &[vec![0.6, 0.8], vec![1.0, 0.0]], 7);
        assert_eq!(v["object"], "list");
        assert_eq!(v["data"][1]["index"], 1);
        assert_eq!(v["data"][0]["embedding"].as_array().unwrap().len(), 2);
        assert_eq!(v["usage"]["prompt_tokens"], 7);
        assert_eq!(v["bfi"]["dimensions"], 2);
        assert_eq!(v["bfi"]["pooling"], "last-token");
        assert_eq!(v["bfi"]["normalised"], true);
        assert_eq!(v["bfi"]["revision"], "r2");
    }

    #[test]
    fn regression_support_names_the_recipe_before_the_first_embed() {
        // regression: the revision was readable only from an embed response.
        let webgpu = crate::AdapterInfo::unsupported("no adapter");
        let cpu = crate::CpuInfo { simd: true, threads: 1, kv_budget_bytes: 1, max_memory_bytes: 2, device_memory_bytes: None };
        let mut embedding = crate::Support { webgpu, cpu }.to_json()["embedding"].take();
        assert_eq!(embedding["revision"], EMBED_RECIPE_REVISION);
        embedding["dimensions"] = json!(2);
        assert_eq!(embedding, response_json(&EmbedRecipe::GENERAL, &[vec![0.6, 0.8]], 1)["bfi"]);
    }

    #[test]
    fn regression_a_model_reports_its_own_revision_and_support_lists_it() {
        // regression: one revision stood for every model, so a change to one model's recipe
        // made the vectors stored for all the others stale.
        let webgpu = crate::AdapterInfo::unsupported("no adapter");
        let cpu = crate::CpuInfo { simd: true, threads: 1, kv_budget_bytes: 1, max_memory_bytes: 2, device_memory_bytes: None };
        let support = crate::Support { webgpu, cpu }.to_json();
        assert_eq!(
            support["embeddingModels"],
            json!({ "qwen3-embedding-0.6b": { "revision": "r3", "pooling": "last-token", "normalised": true } })
        );
        assert_eq!(support["embedding"]["revision"], "r2");
        assert_eq!(response_json(&EMBED_RECIPES[0], &[vec![1.0]], 1)["bfi"]["revision"], "r3");
    }
}
