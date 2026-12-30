//! [`ToolStop`]: ends a native generation at the token that completes a tool call.

use crate::openai::stream_text::StreamText;
use crate::sample::SampleParams;
use crate::tokenize::Tokenizer;
use crate::tools::{tools_on, OfferedTools, ToolCallWatch};

/// The reply of one sequence and the watch over it, both grown a token at a time.
#[derive(Debug, Default)]
pub(super) struct ToolStop {
    text: StreamText,
    watch: ToolCallWatch,
    /// By name only: that a reply is a call does not depend on the types of its arguments.
    tools: OfferedTools,
}

impl ToolStop {
    /// `None` when a reply under `params` cannot call a tool.
    pub(super) fn new(params: &SampleParams) -> Option<Self> {
        tools_on(params).then(|| Self { tools: OfferedTools::named(&params.tool_names), ..Self::default() })
    }

    /// Append generated token `id`: whether the reply is now a complete tool call. A reply
    /// holding an id the tokenizer cannot decode has no text, so it never is one.
    pub(super) fn push(&mut self, tok: &Tokenizer, id: u32) -> bool {
        let changed_from = self.text.push(tok, id);
        self.text.all_decoded() && self.watch.poll(&self.text, changed_from, &self.tools).is_some()
    }
}
