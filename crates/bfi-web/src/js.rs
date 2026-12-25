//! Small `js_sys::Reflect` helpers, plus what `bfi-engine` needs from a browser realm.
//! bfi-web reads browser objects (navigator.gpu, ReadableStream, AbortSignal)
//! dynamically so it needs no `web-sys` features and no `--cfg web_sys_unstable_apis`
//! for the WebGPU types.

use std::collections::VecDeque;

use bfi_engine::{error, ByteSource, EngineError, Host, Kind};
use js_sys::{Function, Object, Reflect, Uint8Array};
use serde_json::Value;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;

pub fn get(target: &JsValue, key: &str) -> JsValue {
    Reflect::get(target, &JsValue::from_str(key)).unwrap_or(JsValue::UNDEFINED)
}

pub fn present(v: &JsValue) -> bool {
    !v.is_undefined() && !v.is_null()
}

/// `target[method](...args)`.
pub fn call(target: &JsValue, method: &str, args: &[JsValue]) -> Result<JsValue, JsValue> {
    let f: Function = get(target, method)
        .dyn_into()
        .map_err(|_| JsValue::from_str(&format!("{method} is not a function")))?;
    let arr = js_sys::Array::new();
    for a in args {
        arr.push(a);
    }
    f.apply(target, &arr)
}

/// 64 random bits from `crypto.getRandomValues`; the time where a realm has no `crypto`.
pub fn random_bits() -> u64 {
    let bytes = Uint8Array::new_with_length(8);
    let filled = call(&get(&js_sys::global(), "crypto"), "getRandomValues", &[bytes.clone().into()]);
    let mut raw = [0; 8];
    bytes.copy_to(&mut raw);
    filled.map_or_else(|_| js_sys::Date::now().to_bits(), |_| u64::from_le_bytes(raw))
}

/// `signal?.aborted === true`.
pub fn aborted(signal: Option<&Object>) -> bool {
    signal.is_some_and(|s| get(s, "aborted").as_bool() == Some(true))
}

/// An engine error as the JS `Error` hosts branch on (its message is the contract).
pub fn js_error(e: EngineError) -> JsValue {
    js_sys::Error::new(&e.to_string()).into()
}

/// A JSON value as a plain JS object (records are small; `JSON.parse` is exact).
pub fn to_js(v: &Value) -> JsValue {
    js_sys::JSON::parse(&v.to_string()).unwrap_or(JsValue::UNDEFINED)
}

/// A plain JS object as JSON; `None` for anything `JSON.stringify` cannot represent.
pub fn to_json(v: &JsValue) -> Option<Value> {
    if !present(v) {
        return None;
    }
    let text = js_sys::JSON::stringify(v).ok()?.as_string()?;
    serde_json::from_str(&text).ok()
}

/// The browser realm: `Date.now()` and a macrotask yield.
pub struct WebHost;

impl Host for WebHost {
    /// wasm32 has no `SystemTime`.
    fn now_secs(&self) -> u64 {
        (js_sys::Date::now() / 1000.0) as u64
    }

    /// A browser has no stderr.
    fn warn(&self, problem: &str) {
        let console = get(&js_sys::global(), "console");
        let _ = call(&console, "warn", &[format!("bfi: {problem}").into()]);
    }

    /// Resolve on the next macrotask (`setTimeout(…, 0)`), so the host's event loop runs
    /// — an `AbortSignal` fired by a click is seen, the page paints. Resolves at once
    /// where there is no `setTimeout`.
    async fn yield_now(&self) {
        let global = js_sys::global();
        let set_timeout = get(&global, "setTimeout");
        if !set_timeout.is_function() {
            return;
        }
        let promise = js_sys::Promise::new(&mut |resolve, _reject| {
            let _ = call(&global, "setTimeout", &[resolve.into(), JsValue::from_f64(0.0)]);
        });
        let _ = JsFuture::from(promise).await;
    }
}

/// The host's `ReadableStream<Uint8Array>`s, read chunk by chunk (each copied into wasm
/// memory, then dropped). A load reads one stream per file: the source ends once after
/// each (a `loraAdapter`'s safetensors, then the primary's, then a `draftModel`'s — see
/// [`StreamSource::then`]).
/// [`StreamSource::release`] gives the streams back.
pub struct StreamSource {
    /// The stream being read first; later ones follow.
    readers: VecDeque<JsValue>,
}

impl StreamSource {
    pub fn new(chunks: &Object) -> Result<Self, EngineError> {
        let mut source = Self { readers: VecDeque::new() };
        source.then(chunks)?;
        Ok(source)
    }

    /// Read `chunks` after the streams already queued (the draft model's bytes).
    pub fn then(&mut self, chunks: &Object) -> Result<(), EngineError> {
        let reader = call(chunks, "getReader", &[])
            .map_err(|e| error(Kind::LoadFailed, format!("chunks is not a ReadableStream: {e:?}")))?;
        self.readers.push_back(reader);
        Ok(())
    }

    pub fn release(&self) {
        for reader in &self.readers {
            let _ = call(reader, "releaseLock", &[]);
        }
    }
}

impl ByteSource for StreamSource {
    async fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        let Some(reader) = self.readers.front() else {
            return Ok(None);
        };
        let read = call(reader, "read", &[])
            .map_err(|e| error(Kind::LoadFailed, format!("reader.read threw: {e:?}")))?;
        let res = JsFuture::from(js_sys::Promise::from(read))
            .await
            .map_err(|e| error(Kind::LoadFailed, format!("stream errored: {e:?}")))?;
        if get(&res, "done").as_bool() == Some(true) {
            // This stream is finished: hand it back and let the next one start.
            if let Some(done) = self.readers.pop_front() {
                let _ = call(&done, "releaseLock", &[]);
            }
            return Ok(None);
        }
        Ok(Some(Uint8Array::new(&get(&res, "value")).to_vec()))
    }
}
