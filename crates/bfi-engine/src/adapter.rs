//! The LoRA adapter a `load` may bring along (own-model spec §4 Serve: lora-adapter → base +
//! adapter on bfi).
//!
//! It is requested as `loraAdapter: { config, totalBytes, architecture? }`: `config` is the
//! parsed `adapter_config.json`, and the `adapter_model.safetensors` bytes (`totalBytes` of
//! them) come FIRST on the load's [`ByteSource`], ending once, before the base GGUF — the
//! merge happens as the base's tensors stream in, so the adapter must be whole by then. The
//! adapter is held in memory (adapters are megabytes; the base still streams). A refused
//! adapter fails the load with `adapter_refused:`; a model never silently serves without
//! the adapter it was asked for.

use std::sync::Arc;

use bfi_gguf::ModelHeader;
use bfi_models::lora::MergedType;
use bfi_models::{LoraAdapter, LoraConfig};
use serde_json::{json, Value};

use crate::errors::{error, EngineError, Kind};
use crate::stream::ByteSource;

/// `loraAdapter` as the engine sees it. Validated at load, so a bad request is an error
/// there rather than an adapter quietly dropped.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraSpec {
    pub total_bytes: f64,
    pub config: Value,
    /// The base architecture the adapter was trained for (an `ArtifactManifest`'s
    /// `architecture`), checked against the GGUF.
    pub architecture: Option<String>,
    /// `dir`: the folder the adapter's files are read from (`adapter_config.json` and
    /// `adapter_model.safetensors`), where a host asks what a load takes without streaming
    /// the adapter ([`crate::fit`]). A `load` takes the bytes of its stream and has none.
    pub dir: Option<String>,
}

impl LoraSpec {
    /// From a `load` options object: present whenever `loraAdapter` is an object.
    pub fn from_options(opts: Option<&Value>) -> Option<Self> {
        let spec = opts?.get("loraAdapter")?.as_object()?;
        Some(Self {
            total_bytes: spec.get("totalBytes").and_then(Value::as_f64).unwrap_or(0.0),
            config: spec.get("config").cloned().unwrap_or(Value::Null),
            architecture: spec.get("architecture").and_then(Value::as_str).map(str::to_string),
            dir: spec.get("dir").and_then(Value::as_str).map(str::to_string),
        })
    }
}

/// What `load` reports of the merged adapter (`BfiModelInfo.loraAdapter`).
#[derive(Debug, Clone, PartialEq)]
pub struct LoraSummary {
    pub targets: usize,
    pub rank: usize,
    pub scale: f32,
}

impl LoraSummary {
    pub fn of(adapter: &LoraAdapter) -> Self {
        Self { targets: adapter.len(), rank: adapter.config().r, scale: adapter.scale() }
    }

    pub fn to_json(&self) -> Value {
        json!({ "targets": self.targets, "rank": self.rank, "scale": self.scale })
    }
}

/// The WebGPU engine merges an adapter's targets on the CPU and uploads each merged target
/// as one `ty` buffer (`bfi_models::lora::StreamMerge::resident`). One bigger than the
/// device's largest buffer is refused ([`LoraAdapter::check_merged_fits`]), once the base's
/// header is known and before any weight is uploaded.
#[cfg_attr(not(feature = "webgpu"), allow(dead_code))]
pub(crate) fn check_gpu_merge(
    adapter: &LoraAdapter,
    header: &ModelHeader,
    ty: MergedType,
    max_buffer_bytes: u64,
) -> Result<(), EngineError> {
    adapter.check_merged_fits(header, ty, max_buffer_bytes).map_err(|e| error(Kind::AdapterRefused, e))
}

/// The EXCLUSIVE bound on an `adapter_model.safetensors` a load takes: under 2 GiB, so the
/// largest accepted size (2^31 − 1) is never over `isize::MAX` on wasm32, the most a `Vec`
/// may hold there. A LoRA adapter is megabytes (rank 64 over every linear of an 8B model is
/// ~350 MB as f32); the bound keeps a host-supplied `totalBytes` from sizing an allocation,
/// and the wasm heap whole.
pub const MAX_ADAPTER_BYTES: u64 = 2 << 30;

/// The most the adapter buffer reserves before bytes arrive; it grows as they do, so a
/// declared size never allocates up front.
const INITIAL_ADAPTER_CAPACITY: usize = 16 << 20;

/// Read the adapter's safetensors (the first stream on `source`) and build the adapter.
///
/// Reading stops once the declared `totalBytes` arrived: what follows is the base's, never
/// the adapter's. The adapter stream's own end marker, when the host sends one, is taken
/// (it is the adapter stream's; the base's read must start at the base). A chunk there
/// instead — a host that does not mark stream ends — is the base's first: returned with the
/// adapter, for [`Prefixed`] to hand the base's read ahead of the rest of the stream.
pub(crate) async fn read(
    spec: &LoraSpec,
    source: &mut impl ByteSource,
    on_progress: &mut dyn FnMut(f64, f64),
) -> Result<(Arc<LoraAdapter>, Option<Vec<u8>>), EngineError> {
    let total = declared_bytes(spec.total_bytes)?;
    let refused = |e: bfi_models::LoraError| error(Kind::AdapterRefused, e);
    let config = LoraConfig::from_value(&spec.config).map_err(refused)?;
    let mut bytes = Vec::with_capacity(total.min(INITIAL_ADAPTER_CAPACITY));
    while bytes.len() < total {
        let Some(chunk) = source.next_chunk().await? else { break };
        if bytes.len() + chunk.len() > total {
            return Err(error(
                Kind::LoadFailed,
                format!("the adapter stream runs past its {total} declared bytes"),
            ));
        }
        reserve_for(&mut bytes, chunk.len(), total);
        bytes.extend_from_slice(&chunk);
        on_progress(bytes.len() as f64, spec.total_bytes);
    }
    if bytes.len() as f64 != spec.total_bytes {
        return Err(error(
            Kind::LoadFailed,
            format!("the adapter stream ended at {} of {} bytes", bytes.len(), spec.total_bytes),
        ));
    }
    let first = source.next_chunk().await?;
    let adapter = LoraAdapter::from_parts(config, &bytes).map_err(refused)?;
    let adapter = Arc::new(match &spec.architecture {
        Some(arch) => adapter.with_architecture(arch.clone()),
        None => adapter,
    });
    Ok((adapter, first))
}

/// The stream as the base's read gets it after an adapter: the chunk the adapter's read took
/// past its end — a host that did not mark the adapter stream's end had the base's first
/// chunk there — before all that `inner` still has.
pub(crate) struct Prefixed<'s, S: ByteSource + ?Sized> {
    first: Option<Vec<u8>>,
    inner: &'s mut S,
}

impl<'s, S: ByteSource + ?Sized> Prefixed<'s, S> {
    pub(crate) fn new(first: Option<Vec<u8>>, inner: &'s mut S) -> Self {
        Self { first, inner }
    }
}

impl<S: ByteSource + ?Sized> ByteSource for Prefixed<'_, S> {
    async fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        match self.first.take() {
            Some(chunk) => Ok(Some(chunk)),
            None => self.inner.next_chunk().await,
        }
    }

    async fn skip_rest(&mut self) -> Result<(), EngineError> {
        self.first = None;
        self.inner.skip_rest().await
    }

    fn still_wanted(&self) -> Result<(), EngineError> {
        self.inner.still_wanted()
    }
}

/// The capacity the adapter buffer grows to so `needed` bytes fit: doubling (amortised
/// growth), never past the declared `total` (`needed <= total`: an overrun is refused
/// before this). `capacity` when they already fit.
fn grown_capacity(capacity: usize, needed: usize, total: usize) -> usize {
    if needed <= capacity {
        return capacity;
    }
    capacity.saturating_mul(2).max(needed).min(total)
}

/// Make room in `bytes` for `incoming` more by [`grown_capacity`], with `reserve_exact`, so
/// the buffer never holds more than the `total` bytes the adapter declared (a plain push
/// doubles past it: a 1.1 GiB adapter would reserve 2 GiB).
fn reserve_for(bytes: &mut Vec<u8>, incoming: usize, total: usize) {
    let target = grown_capacity(bytes.capacity(), bytes.len() + incoming, total);
    if target > bytes.capacity() {
        bytes.reserve_exact(target - bytes.len());
    }
}

/// `loraAdapter.totalBytes` as a byte count: a positive whole number below
/// [`MAX_ADAPTER_BYTES`], else the adapter is refused before a byte is read.
fn declared_bytes(total: f64) -> Result<usize, EngineError> {
    if !(total.is_finite() && total > 0.0 && total.fract() == 0.0) {
        return Err(error(Kind::AdapterRefused, "loraAdapter.totalBytes must be a positive whole number"));
    }
    if total >= MAX_ADAPTER_BYTES as f64 {
        return Err(error(
            Kind::AdapterRefused,
            format!("loraAdapter.totalBytes {total} is at or over the {MAX_ADAPTER_BYTES}-byte adapter limit"),
        ));
    }
    usize::try_from(total as u64).map_err(|_| error(Kind::AdapterRefused, format!("loraAdapter.totalBytes {total} does not fit this host")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::block_on;

    /// A source that yields `streams`, each ending once.
    struct Streams(Vec<Option<Vec<u8>>>);

    impl ByteSource for Streams {
        async fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
            Ok(if self.0.is_empty() { None } else { self.0.remove(0) })
        }
    }

    fn safetensors() -> Vec<u8> {
        bfi_models::lora::write_f32_tensors(&[
            ("model.layers.0.self_attn.q_proj.lora_A.weight", vec![1, 4], vec![1.0; 4]),
            ("model.layers.0.self_attn.q_proj.lora_B.weight", vec![2, 1], vec![0.5; 2]),
        ])
    }

    fn spec(total: f64, config: Value) -> LoraSpec {
        LoraSpec { total_bytes: total, config, architecture: Some("qwen3".into()), dir: None }
    }

    #[test]
    fn regression_lora_spec_parses_from_the_load_options() {
        let s = LoraSpec::from_options(Some(&json!({
            "loraAdapter": { "totalBytes": 64, "config": { "r": 1 }, "architecture": "qwen35" }
        })))
        .unwrap();
        assert_eq!(
            s,
            LoraSpec { total_bytes: 64.0, config: json!({ "r": 1 }), architecture: Some("qwen35".into()), dir: None }
        );
        assert_eq!(
            LoraSpec::from_options(Some(&json!({ "loraAdapter": { "dir": "/models/a1" } }))).unwrap().dir,
            Some("/models/a1".into()),
            "the folder a fit reads the adapter from"
        );
        assert_eq!(LoraSpec::from_options(Some(&json!({ "kvDtype": "f32" }))), None, "absent = no adapter");
        assert_eq!(LoraSpec::from_options(Some(&json!({ "loraAdapter": null }))), None);
        assert_eq!(LoraSpec::from_options(None), None);
        let bad = LoraSpec::from_options(Some(&json!({ "loraAdapter": {} }))).unwrap();
        assert_eq!(bad.total_bytes, 0.0, "kept, so the load refuses it instead of dropping it");
        // Through the one options parser; the draft model never takes the target's adapter.
        let opts = crate::LoadOptions::from_json(Some(&json!({
            "loraAdapter": { "totalBytes": 8, "config": { "r": 1 } }, "draftModel": { "totalBytes": 16 }
        })));
        assert_eq!(opts.lora_adapter.as_ref().map(|s| s.total_bytes), Some(8.0));
        assert_eq!(opts.for_draft().lora_adapter, None);
    }

    #[test]
    fn the_adapter_is_read_from_the_first_stream_and_summarised() {
        let bytes = safetensors();
        let mut source = Streams(vec![Some(bytes.clone()), None, Some(vec![9, 9])]);
        let mut seen = Vec::new();
        let (adapter, first) = block_on(read(&spec(bytes.len() as f64, json!({ "r": 1, "lora_alpha": 2 })), &mut source, &mut |l, t| seen.push((l, t))))
            .unwrap();
        assert_eq!(LoraSummary::of(&adapter), LoraSummary { targets: 1, rank: 1, scale: 2.0 });
        assert_eq!(LoraSummary::of(&adapter).to_json(), json!({ "targets": 1, "rank": 1, "scale": 2.0 }));
        assert_eq!(seen, vec![(bytes.len() as f64, bytes.len() as f64)]);
        assert_eq!(first, None, "the adapter stream's own end marker is the read's, taken");
        assert_eq!(source.0, vec![Some(vec![9, 9])], "the base GGUF's stream is left for the base");
    }

    #[test]
    fn regression_exact_adapter_bytes_stop_the_read_and_the_base_stays_the_loads() {
        let bytes = safetensors();
        // No end marker between the adapter's bytes and the base's (a host that does not mark
        // stream ends): the read stops at the declared bytes. Once it read on and refused the
        // base's first chunk as "the adapter stream runs past its declared bytes".
        let mut source = Streams(vec![Some(bytes.clone()), Some(vec![9, 9])]);
        let (adapter, first) = block_on(read(&spec(bytes.len() as f64, json!({ "r": 1 })), &mut source, &mut |_, _| {})).unwrap();
        assert_eq!(LoraSummary::of(&adapter).targets, 1);
        assert_eq!(first, Some(vec![9, 9]), "the base's first chunk is kept for the base's read");
        assert!(source.0.is_empty(), "nothing past it was touched");
        // Through `Prefixed` the base's read sees the base whole: its first chunk, then the rest.
        let mut prefixed = Prefixed::new(first, &mut source);
        assert_eq!(block_on(prefixed.next_chunk()).unwrap(), Some(vec![9, 9]));
        assert_eq!(block_on(prefixed.next_chunk()).unwrap(), None);
    }

    #[test]
    fn a_bad_adapter_request_is_refused_not_dropped() {
        let bytes = safetensors();
        let run = |s: LoraSpec, stream: Vec<u8>| block_on(read(&s, &mut Streams(vec![Some(stream), None]), &mut |_, _| {}));
        let refused = |r: Result<(Arc<LoraAdapter>, Option<Vec<u8>>), EngineError>| r.err().unwrap();
        assert_eq!(refused(run(spec(0.0, json!({ "r": 1 })), bytes.clone())).kind, Kind::AdapterRefused);
        assert_eq!(refused(run(spec(bytes.len() as f64, json!({ "r": 1, "use_dora": true })), bytes.clone())).kind, Kind::AdapterRefused);
        assert_eq!(refused(run(spec(bytes.len() as f64, json!({ "r": 2 })), bytes.clone())).kind, Kind::AdapterRefused, "rank mismatch");
        let short = refused(run(spec(bytes.len() as f64 + 1.0, json!({ "r": 1 })), bytes.clone()));
        assert_eq!(short.kind, Kind::LoadFailed);
        assert!(short.to_string().starts_with("load_failed: the adapter stream ended"), "{short}");
    }

    #[test]
    fn regression_an_oversized_or_overrunning_adapter_is_refused_before_it_is_buffered() {
        let bytes = safetensors();
        let run = |total: f64, streams: Vec<Option<Vec<u8>>>| {
            block_on(read(&spec(total, json!({ "r": 1 })), &mut Streams(streams), &mut |_, _| {})).err().unwrap()
        };
        let huge = run(MAX_ADAPTER_BYTES as f64 + 1.0, vec![Some(bytes.clone()), None]);
        assert_eq!(huge.kind, Kind::AdapterRefused);
        assert!(huge.to_string().contains("adapter limit"), "{huge}");
        assert_eq!(run(1e300, vec![None]).kind, Kind::AdapterRefused, "never sizes an allocation from it");
        assert_eq!(run(2.5, vec![None]).kind, Kind::AdapterRefused, "a fraction of a byte");
        // Declared 4 bytes, the stream sends more: stopped at the chunk that overruns.
        let mut later = Streams(vec![Some(vec![1, 2, 3]), Some(vec![4, 5]), Some(vec![9; 1 << 20]), None]);
        let over = block_on(read(&spec(4.0, json!({ "r": 1 })), &mut later, &mut |_, _| {})).err().unwrap();
        assert_eq!(over.kind, Kind::LoadFailed);
        assert!(over.to_string().contains("runs past its 4 declared bytes"), "{over}");
        assert_eq!(later.0.len(), 2, "nothing after the overrunning chunk is read");
    }

    #[test]
    fn regression_the_adapter_limit_is_exclusive_and_never_sizes_the_buffer() {
        // Exactly 2^31 is refused: on wasm32 it is over isize::MAX, the most a Vec holds.
        let at = declared_bytes(MAX_ADAPTER_BYTES as f64).unwrap_err();
        assert_eq!(at.kind, Kind::AdapterRefused);
        assert!(at.to_string().contains("adapter limit"), "{at}");
        let below = MAX_ADAPTER_BYTES - 1;
        assert_eq!(declared_bytes(below as f64).ok(), Some(below as usize), "2^31 - 1 is the largest accepted");
        assert!(below <= i32::MAX as u64, "fits a 32-bit Vec");
        // A just-under-limit declaration with a short stream: no up-front 2 GiB allocation,
        // only the bytes that came, then the short stream is the error.
        let short = block_on(read(&spec(below as f64, json!({ "r": 1 })), &mut Streams(vec![Some(vec![1, 2, 3]), None]), &mut |_, _| {}))
            .err()
            .unwrap();
        assert_eq!(short.kind, Kind::LoadFailed);
        assert!(short.to_string().contains("ended at 3 of"), "{short}");
        assert!(INITIAL_ADAPTER_CAPACITY < below as usize);
    }

    #[test]
    fn regression_the_adapter_buffer_never_grows_past_its_declared_total() {
        // The growth math over a total just above 1 GiB, as the buffer would grow it, without
        // allocating: a doubling Vec would reach 2 GiB.
        let total = (1usize << 30) + 12_345;
        for chunk in [64 << 10, (1 << 20) + 3, (5 << 20) + 1, 16 << 20, 300 << 20] {
            let (mut cap, mut len) = (total.min(INITIAL_ADAPTER_CAPACITY), 0usize);
            while len < total {
                let n = chunk.min(total - len);
                cap = grown_capacity(cap, len + n, total);
                assert!(cap <= total, "chunk {chunk}: capacity {cap} past {total}");
                assert!(cap >= len + n, "chunk {chunk}: {} bytes do not fit {cap}", len + n);
                len += n;
            }
            assert_eq!(cap, total, "chunk {chunk}: ends exactly full");
        }
        assert_eq!(grown_capacity(8, 4, 100), 8, "no growth while it fits");
        assert_eq!(grown_capacity(8, 9, 100), 16, "doubles");
        assert_eq!(grown_capacity(8, 40, 100), 40, "or takes what is needed");
        assert_eq!(grown_capacity(64, 65, 100), 100, "never past the total");

        // A real buffer over odd chunk patterns: capacity stays within the total.
        for (total, chunks) in [(1000usize, vec![7usize; 143]), (4096, vec![1000, 1000, 1000, 1096]), (33, vec![1, 31, 1])] {
            let mut bytes = Vec::with_capacity(total.min(4));
            for n in chunks {
                reserve_for(&mut bytes, n, total);
                bytes.extend(std::iter::repeat_n(0u8, n.min(total - bytes.len())));
                assert!(bytes.capacity() <= total, "capacity {} past {total}", bytes.capacity());
            }
        }
    }

    #[test]
    fn regression_adapter_refusals_carry_the_adapter_refused_prefix() {
        let e = error(Kind::AdapterRefused, bfi_models::LoraError::UnsupportedOption("x".into()));
        assert_eq!(e.to_string(), "adapter_refused: lora: unsupported adapter option: x");
    }

    /// A one-layer qwen3 header whose `blk.0.attn_q.weight` is a 4x2 (out x in) F32 matrix.
    fn q_header() -> ModelHeader {
        use bfi_gguf::{MetaValue, TensorInfo, TYPE_F32};
        ModelHeader {
            version: 3,
            alignment: 32,
            metadata: [("general.architecture".to_string(), MetaValue::String("qwen3".into()))].into_iter().collect(),
            tensors: vec![TensorInfo { name: "blk.0.attn_q.weight".into(), dims: vec![4, 2], ggml_type: TYPE_F32, offset: 0 }],
            tensor_data_offset: 0,
            index: Default::default(),
        }
    }

    fn q_lora(b: f32) -> LoraAdapter {
        let st = bfi_models::lora::write_f32_tensors(&[
            ("model.layers.0.self_attn.q_proj.lora_A.weight", vec![1, 4], vec![1.0; 4]),
            ("model.layers.0.self_attn.q_proj.lora_B.weight", vec![2, 1], vec![b; 2]),
        ]);
        LoraAdapter::from_parts(LoraConfig::from_value(&json!({ "r": 1 })).unwrap(), &st).unwrap()
    }

    #[test]
    fn the_gpu_takes_a_merge_whose_largest_target_fits_one_buffer() {
        let (header, adapter) = (q_header(), q_lora(0.5));
        // 2 x 4 weights: 16 bytes as F16, 32 as F32.
        assert!(check_gpu_merge(&adapter, &header, MergedType::F16, 16).is_ok());
        assert!(check_gpu_merge(&adapter, &header, MergedType::F32, 32).is_ok());
        assert!(check_gpu_merge(&q_lora(0.0), &header, MergedType::F32, 1).is_ok(), "a zero adapter merges nothing");
    }

    #[test]
    fn regression_a_merge_over_the_gpu_buffer_limit_is_refused_with_its_size() {
        let e = check_gpu_merge(&q_lora(0.5), &q_header(), MergedType::F32, 16).unwrap_err();
        assert_eq!(e.kind, Kind::AdapterRefused);
        let msg = e.to_string();
        assert!(msg.starts_with("adapter_refused: the merged blk.0.attn_q.weight needs a 32-byte F32 GPU buffer"), "{msg}");
        // The packed F32 base is 32 bytes and its merged F32 copy 32: no growth.
        assert!(msg.contains("16-byte limit (32 bytes of weights after the merge)"), "{msg}");
    }
}
