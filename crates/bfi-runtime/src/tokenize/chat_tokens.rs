//! What a chat template needs from the tokenizer beside its own text.

use super::Tokenizer;
use crate::chat::ChatTemplate;

impl Tokenizer {
    /// The model's chat template with the BOS / EOS text it may emit and which of the two
    /// [`Tokenizer::encode`] adds itself. A model without a template, a BOS or an EOS has
    /// `""` there. [`Tokenizer::chat_template`] is the bare text.
    pub fn model_chat_template(&self) -> ChatTemplate<'_> {
        ChatTemplate {
            source: self.chat_template().unwrap_or_default(),
            bos: self.token_text(self.bos_id),
            eos: self.token_text(self.eos_id),
            add_bos: self.add_bos,
            add_eos: self.add_eos,
        }
    }

    /// The vocab text of `id`, control tokens included (`decode` drops SentencePiece's).
    fn token_text(&self, id: Option<u32>) -> &str {
        id.and_then(|id| self.tokens.get(id as usize)).map_or("", String::as_str)
    }
}
