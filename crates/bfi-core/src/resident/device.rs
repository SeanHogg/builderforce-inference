//! Opening the wgpu device.
//!
//! wasm32: the browser cannot block, so CubeCL's synchronous device init
//! (`DeviceService::init` → `future::block_on`) would panic. [`open_webgpu`]
//! instead awaits the adapter (high performance) and the device with the adapter's own
//! limits and features (so `shader-f16` is enabled when offered), and registers a CubeCL
//! server for them. `WgpuRuntime::client` then *loads* that registered server instead of
//! initialising one. Every engine of a page shares the device while it lives. CubeCL takes
//! one server per device id and never lets go of it, so every device gets an id of its own
//! (`request_device`). A browser that refuses the adapter or the device is an error.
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

use cubecl::prelude::Runtime;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

#[cfg(not(target_family = "wasm"))]
use super::adapter::AdapterIdentity;
use super::busy::DeviceEpoch;
#[cfg(not(target_family = "wasm"))]
use super::opening::{Opening, Stage, ADAPTER_LIMIT, DEVICE_LIMIT, RESTART};
use super::Gpu;

/// An open device: what every engine on it shares.
#[derive(Clone)]
struct OpenDevice {
    client: super::ResidentClient,
    /// CubeCL's own, kept for error-scoped allocations and `device.lost` (health.rs):
    /// CubeCL exposes neither.
    device: wgpu::Device,
    health: super::health::DeviceHealth,
    epoch: DeviceEpoch,
}

impl OpenDevice {
    /// One engine's view of it.
    fn gpu(&self) -> Gpu {
        Gpu::new(self.client.clone(), self.device.clone(), self.health.clone(), self.epoch)
    }
}

#[cfg(target_family = "wasm")]
thread_local! {
    /// The page's device: the one its engines share.
    static PAGE: std::cell::RefCell<Option<OpenDevice>> = const { std::cell::RefCell::new(None) };
}

/// The page's device while it lives. A lost one is destroyed: if it only stopped answering,
/// it still holds the old model's memory.
#[cfg(target_family = "wasm")]
fn page_device() -> Option<OpenDevice> {
    let open = PAGE.with_borrow(Clone::clone)?;
    if open.health.is_lost() {
        open.device.destroy();
        return None;
    }
    Some(open)
}

/// What [`open_webgpu`] found. A device that nobody takes, because its opening was given up
/// meanwhile, is destroyed when this drops.
#[cfg(target_family = "wasm")]
pub struct FoundGpu {
    open: OpenDevice,
    /// Opened for this caller, and not the page's yet.
    new: bool,
}

#[cfg(target_family = "wasm")]
impl FoundGpu {
    /// Take the device, which becomes the page's unless the page got one meanwhile.
    pub fn take(mut self) -> Gpu {
        if self.new {
            if let Some(page) = page_device() {
                return page.gpu();
            }
            self.new = false;
            PAGE.set(Some(self.open.clone()));
        }
        self.open.gpu()
    }
}

#[cfg(target_family = "wasm")]
impl Drop for FoundGpu {
    fn drop(&mut self) {
        if self.new {
            self.open.device.destroy();
        }
    }
}

/// The page's device, or a new one if there is none or it was lost. `Err` with the reason
/// when none opens; a later call tries again.
#[cfg(target_family = "wasm")]
pub async fn open_webgpu() -> Result<FoundGpu, String> {
    if let Some(open) = page_device() {
        return Ok(FoundGpu { open, new: false });
    }
    let options = cubecl::wgpu::RuntimeOptions::default();
    let epoch = DeviceEpoch::now(&options);
    let (id, device) = request_device(options).await?;
    let health = super::health::DeviceHealth::default();
    health.watch(&device);
    let open = OpenDevice { client: WgpuRuntime::client(&id), device, health, epoch };
    Ok(FoundGpu { open, new: true })
}

/// A device with an id of its own, asked for as CubeCL asks for its default one: the
/// adapter's own limits and features. Not through CubeCL, which panics when the browser
/// refuses it, and a wasm panic ends the module.
#[cfg(target_family = "wasm")]
async fn request_device(options: cubecl::wgpu::RuntimeOptions) -> Result<(WgpuDevice, wgpu::Device), String> {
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
/// it: opened once.
#[cfg(not(target_family = "wasm"))]
struct NativeDevice {
    open: OpenDevice,
    limits: NativeLimits,
    adapter: AdapterIdentity,
}

#[cfg(not(target_family = "wasm"))]
static NATIVE: Opening<Arc<NativeDevice>> = Opening::new("opening the GPU device", DEVICE_LIMIT);

/// The adapter the device will open on.
#[cfg(not(target_family = "wasm"))]
static ADAPTER: Opening<Facts> = Opening::new("the GPU adapter request", ADAPTER_LIMIT);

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

/// Keeps `guard` while the driver is still in a call that was given up on at its time limit
/// (opening the device, or the adapter request), and says so. It drops when the call returns,
/// and not at all when the process ends first. `false`, and `guard` drops now, when there is
/// no such call. Never waits.
#[cfg(not(target_family = "wasm"))]
pub fn keep_while_stuck(guard: Box<dyn Send>) -> bool {
    NATIVE.keep_while_stuck(guard).or_else(|guard| ADAPTER.keep_while_stuck(guard)).is_ok()
}

/// The process's device panics the next time it opens. Only once, so a second attempt
/// would succeed: there must be none.
#[cfg(all(feature = "test-hooks", not(target_family = "wasm")))]
pub fn panic_on_open() {
    PANIC_ON_OPEN.store(true, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(all(feature = "test-hooks", not(target_family = "wasm")))]
static PANIC_ON_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether this process has asked the driver for an adapter or a device.
#[cfg(all(feature = "test-hooks", not(target_family = "wasm")))]
pub fn driver_asked() -> bool {
    !matches!(NATIVE.seen(), Stage::Idle) || !matches!(ADAPTER.seen(), Stage::Idle)
}

#[cfg(not(target_family = "wasm"))]
fn open_default() -> Result<Arc<NativeDevice>, String> {
    #[cfg(feature = "test-hooks")]
    assert!(!PANIC_ON_OPEN.swap(false, std::sync::atomic::Ordering::SeqCst), "a test's driver");
    let options = cubecl::wgpu::RuntimeOptions::default();
    let epoch = DeviceEpoch::now(&options);
    let setup = cubecl::wgpu::init_setup::<cubecl::wgpu::AutoGraphicsApi>(&WgpuDevice::DefaultDevice, options);
    let health = super::health::DeviceHealth::default();
    health.watch(&setup.device);
    // wgpu's default panics on an uncaptured error, on CubeCL's device
    // thread; record it for `Gpu::checked` / `drain` instead.
    health.capture(&setup.device);
    Ok(Arc::new(NativeDevice {
        limits: NativeLimits::of(&setup.device.limits(), setup.device.features()),
        adapter: setup.adapter.get_info().into(),
        open: OpenDevice { client: WgpuRuntime::client(&WgpuDevice::DefaultDevice), device: setup.device, health, epoch },
    }))
}

/// Native wgpu on [`native_backend`]: the shared device, with the device-lost watch
/// and error capture the browser path has. `None` when it cannot be opened, or once
/// it was lost (a driver reset, a sleep, a wait it never answered): a lost device stays
/// lost for the life of the process, and the engine runs on the CPU.
#[cfg(not(target_family = "wasm"))]
pub fn open_native() -> Option<Gpu> {
    let native = native_device()?;
    if native.open.health.is_lost() {
        return None;
    }
    Some(native.open.gpu())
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

/// [`probe_native`] and [`native_adapter`] of a GPU worth measuring against the CPU: a
/// software adapter is the CPU again, and refused.
#[cfg(not(target_family = "wasm"))]
pub fn measurable_adapter() -> Result<(NativeLimits, AdapterIdentity), String> {
    let (limits, adapter) = probed()?;
    if adapter.is_software() && !software_is_measured() {
        return Err(format!("the only GPU here is a software one ({}), which runs on the CPU", adapter.name));
    }
    Ok((limits, adapter))
}

#[cfg(all(feature = "test-hooks", not(target_family = "wasm")))]
static MEASURE_SOFTWARE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// From now on [`measurable_adapter`] takes a software adapter too: CI has no other.
#[cfg(all(feature = "test-hooks", not(target_family = "wasm")))]
pub fn measure_software_adapters() {
    MEASURE_SOFTWARE.store(true, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(not(target_family = "wasm"))]
fn software_is_measured() -> bool {
    #[cfg(feature = "test-hooks")]
    return MEASURE_SOFTWARE.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(feature = "test-hooks"))]
    false
}

#[cfg(not(target_family = "wasm"))]
type Facts = (NativeLimits, AdapterIdentity);

#[cfg(not(target_family = "wasm"))]
fn probed() -> Result<Facts, String> {
    let live = |native: Arc<NativeDevice>| match native.open.health.lost() {
        Some(why) => Err(format!("the GPU device was lost ({why}); {RESTART}")),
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

/// Set when wgpu answers that there is no adapter.
#[cfg(not(target_family = "wasm"))]
static ADAPTER_MISSING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether this process looked for a GPU and wgpu found none on [`native_backend`]. A
/// driver that panics, hangs or fails to open a device is a GPU that does not work: false.
#[cfg(not(target_family = "wasm"))]
pub fn native_adapter_missing() -> bool {
    ADAPTER_MISSING.load(std::sync::atomic::Ordering::SeqCst)
}

#[cfg(not(target_family = "wasm"))]
pub(super) fn probe_adapter() -> Result<Facts, String> {
    let (_, adapter) = super::block_on(request_adapter(native_backend()))
        .inspect_err(|_| ADAPTER_MISSING.store(true, std::sync::atomic::Ordering::SeqCst))?;
    Ok((NativeLimits::of(&adapter.limits(), adapter.features()), adapter.get_info().into()))
}

#[cfg(all(test, not(target_family = "wasm")))]
#[path = "device_tests.rs"]
mod tests;
