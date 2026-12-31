use std::sync::Arc;

use anyhow::{anyhow, Context};
use bfi_core::{Backend, DType};
use bfi_gguf::{GgufFile, ModelHeader};

use crate::decoder::{self, Decoder};
use crate::kv_plan::{KvShape, SequenceShape};
use crate::lora::LoraAdapter;
#[cfg(not(target_arch = "wasm32"))]
use crate::moe::{ExpertBudget, ExpertStats};
use crate::moe::StopCheck;
use crate::state::{Logits, SeqState, StateCaps, StateLayout};
use crate::step_memory::StepMemory;

/// A tensor that may hold several weights, one below the other: its name in `blk.{i}.`, then
/// each weight's and its rows.
pub(crate) type Parts<const N: usize> = (&'static str, [(&'static str, usize); N]);

/// [`Parts`] of block `layer`.
pub struct FusedTensor {
    pub(crate) layer: usize,
    pub(crate) name: &'static str,
    pub(crate) parts: Vec<(&'static str, usize)>,
}

impl FusedTensor {
    pub(crate) fn new<const N: usize>(layer: usize, (name, parts): Parts<N>) -> Self {
        Self { layer, name, parts: parts.to_vec() }
    }
}

/// One registered architecture (qwen3, qwen35, …).
pub trait Architecture: Send + Sync {
    fn name(&self) -> &'static str;
    /// The attention shape of a load of `header` (whose `general.architecture` is this one);
    /// `n_layer` counts every block it runs, also one that keeps no K/V. Refuses what the load
    /// refuses of a header: it is the load's own parse.
    fn kv_shape(&self, header: &ModelHeader) -> anyhow::Result<KvShape>;
    /// What a load of `header` keeps for a sequence, each layer by its kind: the load's own
    /// config (`crate::streamed::StreamedConfig`) says it. Refuses what [`Self::kv_shape`] does.
    fn sequence_shape(&self, header: &ModelHeader) -> anyhow::Result<SequenceShape>;
    /// What a step of a load of `header`, its cache stored as `kv`, holds at its fullest. Required,
    /// so that no architecture is planned as if its layers held nothing. Refuses what
    /// [`Self::kv_shape`] does.
    fn step_memory(&self, header: &ModelHeader, kv: DType) -> anyhow::Result<StepMemory>;
    /// The bytes by which a load of `header` widens a part of a tensor: what that part takes in
    /// memory over what it would as the type its tensor is held as ([`crate::weight_memory()`]).
    fn widened_bytes(&self, header: &ModelHeader) -> anyhow::Result<u64> {
        let _ = header;
        Ok(0)
    }
    /// Whether a load of `header` leaves tensor `name` in the file: an MTP block's, in a family
    /// that does not load them.
    fn leaves_out(&self, header: &ModelHeader, name: &str) -> bool {
        let _ = (header, name);
        false
    }
    /// Whether the load cuts tensor `name` into several weights: it is then read by row, and
    /// never multiplied by itself.
    fn splits(&self, name: &str) -> bool {
        let _ = name;
        false
    }
    /// The tensors in which a file with `header` may hold several weights that another file
    /// has one by one, by layer. Refuses what [`Self::kv_shape`] does.
    fn fused_tensors(&self, header: &ModelHeader) -> anyhow::Result<Vec<FusedTensor>> {
        let _ = header;
        Ok(Vec::new())
    }
    /// Load with no adapter.
    fn load_gguf(
        &self,
        file: &GgufFile,
        backend: Arc<dyn Backend>,
    ) -> anyhow::Result<Box<dyn Model>> {
        self.load_gguf_adapted(file, backend, None)
    }
    /// Load, merging `adapter` into the weights it targets as they are placed
    /// (`crate::weights::WeightSource`). [`load_model_with`] checks the adapter against the
    /// header first.
    fn load_gguf_adapted(
        &self,
        file: &GgufFile,
        backend: Arc<dyn Backend>,
        adapter: Option<&LoraAdapter>,
    ) -> anyhow::Result<Box<dyn Model>>;
    /// Load everything but the experts, which are read from `file` when a token needs them and
    /// take at most `budget`. The default refuses: an architecture without experts has none to
    /// read.
    #[cfg(not(target_arch = "wasm32"))]
    fn load_gguf_paged(&self, file: &GgufFile, backend: Arc<dyn Backend>, budget: ExpertBudget) -> anyhow::Result<PagedModel> {
        let _ = (file, backend, budget);
        Err(no_experts(self.name()))
    }
}

/// A model that reads its experts when it needs them, and the counters of those reads.
#[cfg(not(target_arch = "wasm32"))]
pub type PagedModel = (Box<dyn Model>, Arc<ExpertStats>);

/// Why a model of architecture `name` is not paged.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn no_experts(name: &str) -> anyhow::Error {
    anyhow!("architecture '{name}': expert paging needs a mixture-of-experts model")
}

/// Loaded weights + a forward that writes last-token logits (or every position's).
pub trait Model: Send + Sync {
    fn architecture(&self) -> &'static str;
    fn n_layer(&self) -> usize;
    fn n_embd(&self) -> usize;
    fn n_vocab(&self) -> usize;
    fn n_ctx(&self) -> usize;
    fn n_head(&self) -> usize;
    fn n_head_kv(&self) -> usize;
    fn head_dim(&self) -> usize;
    /// The batched decoder pass, for an architecture that has one (qwen3, qwen35). The
    /// default [`Model::forward_each`] runs on it; such an architecture's `forward` is
    /// `crate::decoder::forward_last(self, …)`.
    fn decoder(&self) -> Option<&dyn Decoder> {
        None
    }
    /// Last-token logits for `tokens`; `state` advances by `tokens.len()`. Required, so an
    /// architecture cannot compile without a forward pass.
    fn forward(
        &self,
        tokens: &[u32],
        pos: &[i32],
        state: &mut SeqState,
    ) -> anyhow::Result<Logits>;
    /// Logits for EVERY position of `tokens`: row `i` is the next-token distribution after
    /// `tokens[..=i]`, and `state` advances by `tokens.len()` exactly as [`Model::forward`]
    /// does. Speculative decoding verifies a k-token draft with one call. With a
    /// [`Model::decoder`] this is one batched pass; otherwise one `forward` per token —
    /// correct for any architecture, just no speedup.
    fn forward_each(
        &self,
        tokens: &[u32],
        pos: &[i32],
        state: &mut SeqState,
    ) -> anyhow::Result<Vec<Logits>> {
        if let Some(d) = self.decoder() {
            return decoder::forward_rows(d, tokens, pos, state);
        }
        anyhow::ensure!(
            pos.len() == tokens.len(),
            "forward_each: pos len {} != tokens {}",
            pos.len(),
            tokens.len()
        );
        tokens
            .iter()
            .zip(pos)
            .map(|(&t, &p)| self.forward(&[t], &[p], state))
            .collect()
    }
    /// One embedding for `tokens`: the LAST token's hidden state after the output norm,
    /// L2-normalised (`n_embd` floats) — the recipe in [`crate::embed`]. `state` advances by
    /// `tokens.len()` exactly as [`Model::forward`] does; use [`crate::embed_ids`], which
    /// starts the sequence empty. The default refuses: an architecture opts in by overriding.
    fn embed_last(
        &self,
        tokens: &[u32],
        pos: &[i32],
        state: &mut SeqState,
    ) -> anyhow::Result<Vec<f32>> {
        let _ = (tokens, pos, state);
        anyhow::bail!("architecture '{}' has no embedding pass", self.architecture())
    }
    /// Whether [`Self::embed_last`] has a pass to run.
    fn embeds(&self) -> bool {
        false
    }
    fn state_layout(&self) -> StateLayout;
    /// An empty sequence for one that starts with `tokens` tokens. On the host it has room for these
    /// and a few more ([`crate::kv_rows`]), and a pass that needs more makes it.
    fn start_state(&self, tokens: usize) -> anyhow::Result<SeqState> {
        self.new_state(crate::kv_rows(tokens, self.n_ctx()))
    }
    /// An empty sequence with room for `n_ctx` tokens. Fallible, because a device can run
    /// out of memory; host memory is what the default allocates, all of it at once.
    fn new_state(&self, n_ctx: usize) -> anyhow::Result<SeqState> {
        let layout = StateLayout { n_ctx, ..self.state_layout() };
        SeqState::allocate_by_kind(&layout, self.recurrent_layers())
    }
    /// Per layer, whether it is a gated-delta one (`crate::layer_kinds`), so a state holds
    /// only what each layer uses. `None` = not declared: every layer gets all the layout names.
    fn recurrent_layers(&self) -> Option<&[bool]> {
        None
    }
    /// What a [`Self::new_state`] can do, known before one is allocated.
    fn state_caps(&self) -> StateCaps {
        self.state_layout().caps()
    }
    /// How many [`Self::new_state`] may be out at once: a device that holds one sequence's
    /// memory, made at load, says 1.
    fn max_states(&self) -> usize {
        usize::MAX
    }
    /// Whether verifying a draft with [`Self::forward_each`] can pay: false where each row is
    /// a device pass and a readback of its own.
    fn batched_verify(&self) -> bool {
        true
    }
    /// End a pass with [`crate::PassStopped`] once `check` says so, until this is called again;
    /// `None`: every pass runs to its end. A model with experts asks before each of them runs.
    /// Others do not ask.
    fn stop_when(&self, check: Option<StopCheck>) {
        let _ = check;
    }
    /// MTP / next-n tensors loaded but not run. Default 0.
    fn mtp_loaded(&self) -> usize {
        0
    }
}

/// Inventory payload. Architectures submit `&'static dyn Architecture`.
pub struct ArchReg(pub &'static dyn Architecture);

inventory::collect!(ArchReg);

pub fn architecture_for(name: &str) -> Option<&'static dyn Architecture> {
    inventory::iter::<ArchReg>()
        .find(|r| r.0.name() == name)
        .map(|r| r.0)
}

/// The architecture `header` names, refusing one that is not registered.
fn registered(header: &ModelHeader) -> anyhow::Result<&'static dyn Architecture> {
    let name = header
        .architecture()
        .ok_or_else(|| anyhow!("GGUF missing metadata key general.architecture"))?;
    architecture_for(name).ok_or_else(|| {
        let known: Vec<&str> = inventory::iter::<ArchReg>().map(|r| r.0.name()).collect();
        anyhow!("unsupported architecture '{name}'; registered: {known:?}")
    })
}

/// [`Architecture::kv_shape`] of the model `header` describes: a header [`load_model`]
/// refuses is refused here, before any weight is read. The weights are not checked.
pub fn check_header(header: &ModelHeader) -> anyhow::Result<KvShape> {
    registered(header)?.kv_shape(header)
}

/// [`Architecture::sequence_shape`] of the model `header` describes: the one source of what a
/// sequence keeps for a plan made before the load, of any registered architecture. Refuses
/// what [`check_header`] refuses.
pub fn sequence_shape(header: &ModelHeader) -> anyhow::Result<SequenceShape> {
    registered(header)?.sequence_shape(header)
}

/// [`Architecture::step_memory`] of the model `header` describes, its cache stored as `kv`.
/// Refuses what [`check_header`] refuses.
pub fn step_memory(header: &ModelHeader, kv: DType) -> anyhow::Result<StepMemory> {
    registered(header)?.step_memory(header, kv)
}

/// Dispatch on `general.architecture`.
pub fn load_model(
    file: &GgufFile,
    backend: Arc<dyn Backend>,
) -> anyhow::Result<Box<dyn Model>> {
    load_model_with(file, backend, None)
}

/// [`load_model`] with a LoRA adapter merged at load. The adapter is checked against the
/// header (architecture, every target present with its shape) before any weight is read;
/// a refusal is a [`crate::LoraError`] in the error chain. A header that cannot be read is its
/// own error, as without an adapter.
pub fn load_model_with(
    file: &GgufFile,
    backend: Arc<dyn Backend>,
    adapter: Option<&LoraAdapter>,
) -> anyhow::Result<Box<dyn Model>> {
    let header = file.header();
    let arch = registered(header);
    let loading = |arch: &dyn Architecture| loading(arch, file);
    if let (Some(_), Ok(arch)) = (adapter, &arch) {
        arch.kv_shape(header).with_context(|| loading(*arch))?;
    }
    let adapter = adapter.map(|a| a.stored_in(header)).transpose()?;
    let arch = arch?;
    arch.load_gguf_adapted(file, backend, adapter.as_deref()).with_context(|| loading(arch))
}

/// [`load_model`] for a model with experts that is larger than memory
/// ([`Architecture::load_gguf_paged`]). A budget in bytes is a stated size.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_model_paged(file: &GgufFile, backend: Arc<dyn Backend>, budget: impl Into<ExpertBudget>) -> anyhow::Result<PagedModel> {
    let arch = registered(file.header())?;
    arch.load_gguf_paged(file, backend, budget.into()).with_context(|| loading(arch, file))
}

fn loading(arch: &dyn Architecture, file: &GgufFile) -> String {
    format!("loading architecture '{}' from {}", arch.name(), file.path.display())
}
