//! Opening the wgpu device.
//!
//! wasm32: the browser cannot block, so CubeCL's synchronous device init
//! (`DeviceService::init` → `future::block_on`) would panic. [`open_webgpu`]
//! instead awaits `cubecl::wgpu::init_setup_async::<WebGpu>`, which requests the
//! adapter (high performance) and the device with the adapter's own limits and
//! features (so `shader-f16` is enabled when offered), and registers the server
//! for `WgpuDevice::DefaultDevice`. `WgpuRuntime::client` then *loads* that
//! registered server instead of initialising one. CubeCL takes one server per device id,
//! so a later engine, the one that replaces a lost device say, gets a wgpu device and an id
//! of its own (`another_device`).
//!
//! CubeCL panics (it `expect`s) when no adapter exists, and a wasm panic aborts
//! the module — so callers must confirm `navigator.gpu.requestAdapter()` first
//! (`bfi-web` does, and rejects with `webgpu_unavailable:` otherwise).
//!
//! Native: the same setup, synchronously (`init_setup`), on the graphics API CubeCL
//! picks ([`native_backend`]: Vulkan, Metal on macOS) — opened ONCE per process and
//! shared, because CubeCL registers one server per device. [`probe_native`] reports
//! that device's limits (or its adapter's, before it opens) so a support record never
//! describes a different GPU than the one the engine computes on, and reports it
//! unsupported once it failed to open or was lost. Both are for good: only a new process
//! gets another device. The driver may also hang or panic while it opens, so that happens
//! on a thread of its own with a time limit (`opening.rs`).

#[cfg(not(target_family = "wasm"))]
use std::sync::Arc;
#[cfg(not(target_family = "wasm"))]
use std::time::Duration;

use cubecl::prelude::Runtime;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

#[cfg(not(target_family = "wasm"))]
use super::adapter::AdapterIdentity;
use super::busy::DeviceEpoch;
#[cfg(not(target_family = "wasm"))]
use super::opening::{Opening, Stage};
use super::Gpu;

/// `Err` with the reason when no device opens.
#[cfg(target_family = "wasm")]
pub async fn open_webgpu() -> Result<Gpu, String> {
    thread_local! {
        static DEFAULT_TAKEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    let options = cubecl::wgpu::RuntimeOptions::default();
    let epoch = DeviceEpoch::now(&options);
    let (id, device) = if DEFAULT_TAKEN.replace(true) {
        another_device(options).await?
    } else {
        let id = WgpuDevice::DefaultDevice;
        let setup = cubecl::wgpu::init_setup_async::<cubecl::wgpu::WebGpu>(&id, options).await;
        (id, setup.device)
    };
    // Keep the raw device for error-scoped allocations and `device.lost`
    // (health.rs); CubeCL exposes neither.
    let health = super::health::DeviceHealth::default();
    health.watch(&device);
    Ok(Gpu::new(WgpuRuntime::client(&id), device, health, epoch))
}

/// A device beside the default one, asked for as CubeCL asks for that: the adapter's own
/// limits and features.
#[cfg(target_family = "wasm")]
async fn another_device(options: cubecl::wgpu::RuntimeOptions) -> Result<(WgpuDevice, wgpu::Device), String> {
    let backend = wgpu::Backend::BrowserWebGpu;
    let (instance, adapter) = request_adapter(backend).await?;
    let wanted = wgpu::DeviceDescriptor {
        required_features: adapter.features().difference(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS),
        required_limits: adapter.limits(),
        memory_hints: wgpu::MemoryHints::MemoryUsage,
        ..Default::default()
    };
    let (device, queue) = adapter.request_device(&wanted).await.map_err(|e| format!("the GPU device would not open: {e}"))?;
    let raw = device.clone();
    let setup = cubecl::wgpu::WgpuSetup { instance, adapter, device, queue, backend };
    Ok((cubecl::wgpu::init_device(setup, options), raw))
}

/// The high-performance adapter on `backend`, the one CubeCL takes for the default device.
async fn request_adapter(backend: wgpu::Backend) -> Result<(wgpu::Instance, wgpu::Adapter), String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: backend.into(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let options = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    };
    let adapter = instance.request_adapter(&options).await.map_err(|e| format!("no {backend:?} GPU adapter: {e}"))?;
    Ok((instance, adapter))
}

/// What a native GPU offers the engine: the limits and `shader-f16` that size its KV
/// cache. Read from the opened DEVICE (or, before one is open, an adapter on the same
/// graphics API), never from a second adapter on another API.
#[cfg(not(target_family = "wasm"))]
#[derive(Clone, Copy, Debug)]
pub struct NativeLimits {
    pub max_buffer_bytes: u64,
    pub max_binding_bytes: u64,
    pub f16: bool,
}

#[cfg(not(target_family = "wasm"))]
impl NativeLimits {
    fn of(limits: &wgpu::Limits, features: wgpu::Features) -> Self {
        Self {
            max_buffer_bytes: limits.max_buffer_size,
            max_binding_bytes: limits.max_storage_buffer_binding_size,
            f16: features.contains(wgpu::Features::SHADER_F16),
        }
    }
}

/// The process's ONE native device. CubeCL registers a single server for
/// `WgpuDevice::DefaultDevice` per process, so every engine (every editor worker) shares
/// it: opened once, its raw `wgpu::Device` kept for error scopes and `device.lost`.
#[cfg(not(target_family = "wasm"))]
struct NativeDevice {
    client: super::ResidentClient,
    device: wgpu::Device,
    limits: NativeLimits,
    adapter: AdapterIdentity,
    health: super::health::DeviceHealth,
    epoch: DeviceEpoch,
}

/// A cold driver takes a second or two to open a device, and no shader is compiled yet (that
/// is the first launch's, under `wait.rs`). A limit hit by mistake costs the user the GPU
/// for the whole session, so it is as long as it can be: with the adapter's it stays under
/// the 30 s a host gives `BfiEngine.create`.
#[cfg(not(target_family = "wasm"))]
static NATIVE: Opening<Arc<NativeDevice>> = Opening::new("opening the GPU device", Duration::from_secs(18));

/// The adapter the device will open on; a request takes up to hundreds of milliseconds.
#[cfg(not(target_family = "wasm"))]
static ADAPTER: Opening<Facts> = Opening::new("the GPU adapter request", Duration::from_secs(10));

/// The graphics API CubeCL opens natively: Vulkan, or Metal on macOS (never DX12).
#[cfg(not(target_family = "wasm"))]
pub fn native_backend() -> wgpu::Backend {
    use cubecl::wgpu::GraphicsApi;
    cubecl::wgpu::AutoGraphicsApi::backend()
}

#[cfg(not(target_family = "wasm"))]
fn native_device() -> Option<Arc<NativeDevice>> {
    NATIVE.result(open_default).ok()
}

/// The process's device panics when it opens (it opens once, so call this first).
#[cfg(all(feature = "test-hooks", not(target_family = "wasm")))]
pub fn panic_on_open() {
    PANIC_ON_OPEN.store(true, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(all(feature = "test-hooks", not(target_family = "wasm")))]
static PANIC_ON_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(not(target_family = "wasm"))]
fn open_default() -> Result<Arc<NativeDevice>, String> {
    #[cfg(feature = "test-hooks")]
    assert!(!PANIC_ON_OPEN.load(std::sync::atomic::Ordering::SeqCst), "a test's driver");
    let options = cubecl::wgpu::RuntimeOptions::default();
    let epoch = DeviceEpoch::now(&options);
    let setup = cubecl::wgpu::init_setup::<cubecl::wgpu::AutoGraphicsApi>(&WgpuDevice::DefaultDevice, options);
    let health = super::health::DeviceHealth::default();
    health.watch(&setup.device);
    // wgpu's default panics on an uncaptured error, on CubeCL's device
    // thread; record it for `Gpu::checked` / `drain` instead.
    health.capture(&setup.device);
    Ok(Arc::new(NativeDevice {
        client: WgpuRuntime::client(&WgpuDevice::DefaultDevice),
        limits: NativeLimits::of(&setup.device.limits(), setup.device.features()),
        adapter: setup.adapter.get_info().into(),
        device: setup.device,
        health,
        epoch,
    }))
}

/// Native wgpu on [`native_backend`]: the shared device, with the device-lost watch
/// and error capture the browser path has. `None` when it cannot be opened, or once
/// it was lost (a driver reset, a sleep, a wait it never answered): a lost device stays
/// lost for the life of the process, and the engine runs on the CPU.
#[cfg(not(target_family = "wasm"))]
pub fn open_native() -> Option<Gpu> {
    let native = native_device()?;
    if native.health.lost().is_some() {
        return None;
    }
    Some(Gpu::new(native.client.clone(), native.device.clone(), native.health.clone(), native.epoch))
}

/// The opened native device's limits (opening it if needed).
#[cfg(not(target_family = "wasm"))]
pub fn native_limits() -> Option<NativeLimits> {
    native_device().map(|n| n.limits)
}

/// Whether a native GPU can serve, and its limits, without opening a device: the
/// opened device's state when there is one (unsupported once it failed to open or
/// was lost), else the high-performance adapter on [`native_backend`], probed once
/// per process (CubeCL requests every feature and limit that adapter offers).
/// Never waits for a device another thread is opening.
#[cfg(not(target_family = "wasm"))]
pub fn probe_native() -> Result<NativeLimits, String> {
    probed().map(|(limits, _)| limits)
}

/// Which GPU [`probe_native`] describes: the opened device's, else the one that would open.
/// It may be a software adapter ([`AdapterIdentity::is_software`]) or an integrated GPU:
/// wgpu takes the best kind present, whatever that is.
#[cfg(not(target_family = "wasm"))]
pub fn native_adapter() -> Result<AdapterIdentity, String> {
    probed().map(|(_, adapter)| adapter)
}

#[cfg(not(target_family = "wasm"))]
type Facts = (NativeLimits, AdapterIdentity);

#[cfg(not(target_family = "wasm"))]
fn probed() -> Result<Facts, String> {
    let live = |native: Arc<NativeDevice>| match native.health.lost() {
        Some(why) => Err(format!("the GPU device was lost ({why}); restart the editor to use it again")),
        None => Ok((native.limits, native.adapter.clone())),
    };
    probed_from(&NATIVE, live, &ADAPTER, probe_adapter)
}

/// `live`'s facts of the opened device, or the adapter's while none is open.
#[cfg(not(target_family = "wasm"))]
fn probed_from<D: Clone + Send + 'static, F: Clone + Send + 'static>(
    device: &'static Opening<D>,
    live: impl Fn(D) -> Result<F, String>,
    adapter: &'static Opening<F>,
    probe: fn() -> Result<F, String>,
) -> Result<F, String> {
    match device.seen() {
        Stage::Done(Ok(opened)) => live(opened),
        Stage::Done(Err(why)) => Err(why),
        Stage::Idle => adapter.result(probe),
        // Whoever opens it probed the adapter first, as a rule.
        Stage::Running(_) => match adapter.seen() {
            Stage::Done(facts) => facts,
            _ => Err("the GPU device is still opening".into()),
        },
    }
}

#[cfg(not(target_family = "wasm"))]
pub(super) fn probe_adapter() -> Result<Facts, String> {
    let (_, adapter) = super::block_on(request_adapter(native_backend()))?;
    Ok((NativeLimits::of(&adapter.limits(), adapter.features()), adapter.get_info().into()))
}

#[cfg(all(test, not(target_family = "wasm")))]
#[path = "device_tests.rs"]
mod tests;
