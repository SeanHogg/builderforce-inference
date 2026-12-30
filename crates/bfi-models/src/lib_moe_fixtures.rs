//! Toy models with experts, one per MoE family, every matrix of varied F32 values and every
//! width its own, so that a transposed or swapped tensor cannot load.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, Weak};

use bfi_core::{Backend, CpuBackend};
use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{le_bytes_of, lookup_type, synthetic_blocks, GgufFile, MetaValue, TYPE_F32, TYPE_Q8_0};

use super::family_tests::toy_meta;
use super::fixtures::open_bytes;
use crate::dense_model::{assemble, DenseModel};
use crate::family::registry::{GLM4MOE, QWEN3MOE};
use crate::family::Family;
use crate::moe::{Expert, ExpertStore, MoeSpec, ResidentExperts};
use crate::qwen3::Qwen3Config;
use crate::test_fixtures::pattern;
use crate::weights::WeightSource;
use crate::{load_model, Model};

pub(super) const N_EMBD: usize = 32;
pub(super) const N_HEAD: usize = 2;
pub(super) const HEAD_DIM: usize = 16;
pub(super) const N_EXPERT: usize = 5;
pub(super) const N_USED: usize = 2;
pub(super) const N_FF_EXP: usize = 64;
const N_FF: usize = 96;
const N_VOCAB: usize = 12;
const N_SHARED: usize = 2;

pub(super) struct MoeToy {
    pub(super) family: &'static Family,
    pub(super) meta: BTreeMap<String, MetaValue>,
    pub(super) tensors: Vec<TensorWrite>,
    /// The blocks a forward pass runs.
    pub(super) n_layer: usize,
    pub(super) n_rot: usize,
    pub(super) softmax: bool,
    pub(super) scale: f32,
}

/// Tensor `name` of `dims` (innermost first), its values picked by the name.
pub(super) fn tensor(name: &str, dims: &[usize]) -> TensorWrite {
    let seed = name.bytes().fold(7usize, |seed, b| (seed * 31 + usize::from(b)) % 9973);
    let mut values = pattern(dims.iter().product(), seed);
    if name.ends_with("norm.weight") {
        values.iter_mut().for_each(|v| *v = 1.0 + 0.2 * *v);
    }
    let dims = dims.iter().map(|&d| d as u64).collect();
    TensorWrite { name: name.into(), dims, ty: lookup_type(TYPE_F32).unwrap(), data: le_bytes_of(&values) }
}

/// The gate, up and down projections named with `suffix`; `stack` is empty, or how many of
/// them one tensor holds.
fn gated(i: usize, suffix: &str, n_ff: usize, stack: &[usize]) -> [TensorWrite; 3] {
    let part = |name: &str, n_in: usize, n_out: usize| {
        let dims: Vec<usize> = [n_in, n_out].iter().chain(stack).copied().collect();
        tensor(&format!("blk.{i}.{name}{suffix}.weight"), &dims)
    };
    [part("ffn_gate", N_EMBD, n_ff), part("ffn_up", N_EMBD, n_ff), part("ffn_down", n_ff, N_EMBD)]
}

/// The weights of block `i` by name, each with its dims.
pub(super) fn block(i: usize, parts: &[(&str, &[usize])]) -> Vec<TensorWrite> {
    parts.iter().map(|(name, dims)| tensor(&format!("blk.{i}.{name}.weight"), dims)).collect()
}

fn attention(i: usize) -> Vec<TensorWrite> {
    let (q, kv) = (N_HEAD * HEAD_DIM, HEAD_DIM);
    block(i, &[
        ("attn_norm", &[N_EMBD]),
        ("attn_q", &[N_EMBD, q]),
        ("attn_k", &[N_EMBD, kv]),
        ("attn_v", &[N_EMBD, kv]),
        ("attn_output", &[q, N_EMBD]),
        ("attn_q_norm", &[HEAD_DIM]),
        ("attn_k_norm", &[HEAD_DIM]),
    ])
}

fn experts(i: usize) -> Vec<TensorWrite> {
    let router = tensor(&format!("blk.{i}.ffn_gate_inp.weight"), &[N_EMBD, N_EXPERT]);
    [router].into_iter().chain(gated(i, "_exps", N_FF_EXP, &[N_EXPERT])).collect()
}

/// Block `i`'s FFN and its pre-norm, called `norm`: a dense one in block 0, else routed experts
/// with a selection bias, and shared ones.
pub(super) fn mixed_ffn(i: usize, norm: &str) -> Vec<TensorWrite> {
    let mut tensors = vec![tensor(&format!("blk.{i}.{norm}.weight"), &[N_EMBD])];
    if i == 0 {
        tensors.extend(gated(i, "", N_FF, &[]));
        return tensors;
    }
    tensors.extend(experts(i));
    tensors.push(tensor(&format!("blk.{i}.exp_probs_b.bias"), &[N_EXPERT]));
    tensors.extend(gated(i, "_shexp", N_SHARED * N_FF_EXP, &[]));
    tensors
}

fn head() -> Vec<TensorWrite> {
    vec![tensor("token_embd.weight", &[N_EMBD, N_VOCAB]), tensor("output_norm.weight", &[N_EMBD]), tensor("output.weight", &[N_EMBD, N_VOCAB])]
}

impl MoeToy {
    fn new(family: &'static Family, n_block: u32, n_rot: usize, tensors: Vec<TensorWrite>) -> Self {
        let mut toy = Self { family, meta: toy_meta(family.name, n_block), tensors, n_layer: n_block as usize, n_rot, softmax: true, scale: 1.0 };
        for (key, value) in [
            ("embedding_length", N_EMBD),
            ("feed_forward_length", N_FF),
            ("context_length", 16),
            ("attention.key_length", HEAD_DIM),
            ("attention.value_length", HEAD_DIM),
            ("rope.dimension_count", n_rot),
            ("expert_count", N_EXPERT),
            ("expert_used_count", N_USED),
            ("expert_feed_forward_length", N_FF_EXP),
        ] {
            toy.set(key, MetaValue::U32(value as u32));
        }
        toy
    }

    /// Two layers of experts.
    pub(super) fn qwen3moe() -> Self {
        let mut tensors = head();
        for i in 0..2 {
            tensors.extend(attention(i));
            tensors.push(tensor(&format!("blk.{i}.ffn_norm.weight"), &[N_EMBD]));
            tensors.extend(experts(i));
        }
        Self::new(&QWEN3MOE, 2, HEAD_DIM, tensors)
    }

    /// Three layers with [`mixed_ffn`]s, whose other tensors are `tensors`, routed by a sigmoid;
    /// and an MTP block whose tensors no layer could load.
    pub(super) fn mixed(family: &'static Family, n_rot: usize, mut tensors: Vec<TensorWrite>) -> Self {
        tensors.extend(head());
        tensors.push(tensor("blk.3.nextn.eh_proj.weight", &[2 * N_EMBD, N_EMBD]));
        tensors.push(tensor("blk.3.attn_output.bias", &[N_EMBD]));
        tensors.push(tensor("blk.3.ffn_gate_exps.weight", &[N_EMBD, 1, 2]));
        let mut toy = Self::new(family, 4, n_rot, tensors);
        (toy.n_layer, toy.softmax, toy.scale) = (3, false, 1.5);
        toy.set("nextn_predict_layers", MetaValue::U32(1));
        toy.set("leading_dense_block_count", MetaValue::U32(1));
        toy.set("expert_shared_count", MetaValue::U32(N_SHARED as u32));
        toy.set("expert_gating_func", MetaValue::U32(2));
        toy.set("expert_weights_norm", MetaValue::Bool(true));
        toy.set("expert_weights_scale", MetaValue::F32(1.5));
        toy
    }

    pub(super) fn glm4moe() -> Self {
        let mut tensors = Vec::new();
        for i in 0..3 {
            tensors.extend(attention(i));
            for (name, len) in [("attn_q", N_HEAD * HEAD_DIM), ("attn_k", HEAD_DIM), ("attn_v", HEAD_DIM)] {
                tensors.push(tensor(&format!("blk.{i}.{name}.bias"), &[len]));
            }
            tensors.extend(mixed_ffn(i, "post_attention_norm"));
        }
        Self::mixed(&GLM4MOE, HEAD_DIM / 2, tensors)
    }

    /// Set the header's `{arch}.{key}`.
    pub(super) fn set(&mut self, key: &str, value: MetaValue) {
        self.meta.insert(format!("{}.{key}", self.family.name), value);
    }

    /// Add tensor `name` of `dims`.
    pub(super) fn add(&mut self, name: &str, dims: &[usize]) {
        self.tensors.push(tensor(name, dims));
    }

    /// Leave out every tensor whose name ends with `suffix`.
    pub(super) fn drop_tensors(&mut self, suffix: &str) {
        self.tensors.retain(|t| !t.name.ends_with(suffix));
    }

    /// The same model with Q8_0 experts of made-up values.
    pub(super) fn with_packed_experts(mut self) -> Self {
        for (i, t) in self.tensors.iter_mut().enumerate().filter(|(_, t)| t.name.ends_with("_exps.weight")) {
            let blocks = t.dims.iter().product::<u64>() as usize / 32;
            (t.ty, t.data) = (lookup_type(TYPE_Q8_0).unwrap(), synthetic_blocks(TYPE_Q8_0, blocks, i as u32).unwrap());
        }
        self
    }

    pub(super) fn open(&self) -> (tempfile::TempDir, GgufFile) {
        open_bytes(&write_gguf(&self.meta, &self.tensors).unwrap())
    }

    pub(super) fn load(&self) -> anyhow::Result<Box<dyn Model>> {
        let (_dir, file) = self.open();
        load_model(&file, Arc::new(CpuBackend))
    }

    /// Why the model does not load.
    pub(super) fn refusal(&self) -> String {
        match self.load() {
            Ok(_) => panic!("the toy loads"),
            Err(e) => format!("{e:#}"),
        }
    }

    /// The model over a store that hands out `capacity` experts at once.
    pub(super) fn load_limited(&self, capacity: usize) -> (DenseModel, Arc<LimitedExperts>) {
        let (_dir, file) = self.open();
        let cfg = self.family.parse(file.header()).unwrap();
        let src = WeightSource::new(&file, None);
        let all = ResidentExperts::load(&src, &CpuBackend, cfg.moe.as_ref().unwrap(), cfg.base.n_layer, cfg.base.n_embd).unwrap();
        let store = Arc::new(LimitedExperts { all, capacity, out: Mutex::default(), asked: Mutex::default() });
        let open = |_: &dyn Backend, _: &MoeSpec, _: &Qwen3Config| -> anyhow::Result<Arc<dyn ExpertStore>> { Ok(store.clone()) };
        let model = assemble(self.family, cfg, Arc::new(CpuBackend), Some(&open), &mut |b, name| src.optional(b, name)).unwrap();
        (model, store)
    }
}

/// A store that hands out `capacity` experts at once, as copies made for each request, and
/// fails when it is asked for more or while any are still out.
pub(super) struct LimitedExperts {
    all: ResidentExperts,
    capacity: usize,
    out: Mutex<Vec<Weak<Expert>>>,
    /// The layer and expert of every handle given.
    asked: Mutex<Vec<(usize, u32)>>,
}

impl LimitedExperts {
    /// The experts asked for since the last call, none of them twice.
    pub(super) fn take_asked(&self) -> BTreeSet<(usize, u32)> {
        let asked = std::mem::take(&mut *self.asked.lock().unwrap());
        let distinct: BTreeSet<_> = asked.iter().copied().collect();
        assert_eq!(distinct.len(), asked.len(), "an expert runs once per layer: {asked:?}");
        distinct
    }
}

impl ExpertStore for LimitedExperts {
    fn get(&self, layer: usize, experts: &[u32]) -> anyhow::Result<Vec<Arc<Expert>>> {
        assert!(experts.len() <= self.capacity, "{} experts asked for at once", experts.len());
        let mut out = self.out.lock().unwrap();
        assert!(out.iter().all(|expert| expert.strong_count() == 0), "experts of the wave before are still held");
        self.asked.lock().unwrap().extend(experts.iter().map(|&e| (layer, e)));
        let copy = |e: Arc<Expert>| Arc::new(Expert { gate: e.gate.clone(), up: e.up.clone(), down: e.down.clone() });
        let copies: Vec<Arc<Expert>> = self.all.get(layer, experts)?.into_iter().map(copy).collect();
        *out = copies.iter().map(Arc::downgrade).collect();
        Ok(copies)
    }

    fn capacity(&self, _layer: usize) -> usize {
        self.capacity
    }
}
