use std::path::PathBuf;

use anyhow::bail;

use super::fakes::{cache_in, key, FakeClock, FakeContender};
use super::*;

mod stuck;

/// The one error here that is a fault of the GPU.
const FULL: &str = "out of memory";

fn is_full(error: &Error) -> bool {
    error.to_string() == FULL
}

/// Two fake devices, and what was asked of them in which order.
struct Bench<'a> {
    cpu: FakeContender<'a>,
    gpu: FakeContender<'a>,
    /// Before and after the CPU's measurement.
    loads: [Option<f32>; 2],
    gpu_load_error: Option<&'static str>,
    marker: PathBuf,
    asked: Vec<(&'static str, bool)>,
}

/// What one probe asks, and whether the GPU marker is there.
const PROBE: [(&str, bool); 4] = [("load", false), ("cpu", false), ("load", false), ("gpu", true)];

impl<'a> Bench<'a> {
    /// The CPU needs 100 ms per chunk and per step, the GPU `gpu_ms`.
    fn new(cache: &DeviceCache, clock: &'a FakeClock, gpu_ms: u64) -> Self {
        Self {
            cpu: FakeContender::new(clock, 100, 100),
            gpu: FakeContender::new(clock, gpu_ms, gpu_ms),
            loads: [Some(0.1); 2],
            gpu_load_error: None,
            marker: cache.marker_path(&key("a")),
            asked: Vec::new(),
        }
    }

    /// Notes the call, and whether the GPU marker was there.
    fn note(&mut self, call: &'static str) {
        self.asked.push((call, self.marker.exists()));
    }
}

impl Contenders for Bench<'_> {
    fn other_cpu_load(&mut self) -> Option<f32> {
        self.note("load");
        self.loads.rotate_left(1);
        self.loads[1]
    }

    fn cpu(&mut self) -> Result<&mut dyn Contender> {
        self.note("cpu");
        Ok(&mut self.cpu)
    }

    fn gpu(&mut self) -> Result<&mut dyn Contender> {
        self.note("gpu");
        match self.gpu_load_error {
            Some(error) => Err(anyhow!(error)),
            None => Ok(&mut self.gpu),
        }
    }
}

fn run(cache: &DeviceCache, clock: &FakeClock, bench: &mut Bench) -> Outcome {
    choose(cache, &key("a"), Workload::default(), bench, clock, is_full).unwrap()
}

/// As if what failed for `key` had failed a day earlier.
fn a_day_passes(cache: &DeviceCache, key: &DeviceKey) {
    let earlier = |entry: &mut Entry| entry.failed.as_mut().unwrap().at -= 24 * 60 * 60;
    cache.lock().unwrap().update(key, earlier).unwrap();
}

#[test]
fn a_probe_runs_once_and_its_rates_answer_the_next_load() {
    let (dir, clock) = (tempfile::tempdir().unwrap(), FakeClock::default());
    let cache = cache_in(&dir);
    let mut bench = Bench::new(&cache, &clock, 50);
    let first = run(&cache, &clock, &mut bench);
    assert_eq!((first.device, first.reason.as_str()), (ChosenDevice::Gpu, "probe: 2.0x faster than CPU"));
    assert!(first.rates.is_some() && !first.from_cache);
    assert_eq!(bench.asked, PROBE);
    assert!(!bench.marker.exists());

    let mut idle = Bench::new(&cache, &clock, 50);
    assert_eq!(run(&cache_in(&dir), &clock, &mut idle), Outcome { from_cache: true, ..first });
    assert!(idle.asked.is_empty());
}

#[test]
fn what_is_known_is_the_answer_of_the_next_load_and_measures_nothing() {
    let (dir, clock) = (tempfile::tempdir().unwrap(), FakeClock::default());
    let cache = cache_in(&dir);
    let answer = || known(&cache, &key("a"), Workload::default());
    assert_eq!(answer(), None);
    let measured = run(&cache, &clock, &mut Bench::new(&cache, &clock, 50));
    assert_eq!(answer(), Some(Outcome { from_cache: true, ..measured }));
    cache.mark_failed(&key("a"), FULL).unwrap();
    assert_eq!(answer().map(|outcome| outcome.device), Some(ChosenDevice::Cpu), "off the GPU for a day");
}

#[test]
fn another_workload_changes_the_choice_without_a_probe() {
    let (dir, clock) = (tempfile::tempdir().unwrap(), FakeClock::default());
    let cache = cache_in(&dir);
    let mut bench = Bench::new(&cache, &clock, 0);
    // Ten times as fast to read, half as fast to write.
    bench.gpu = FakeContender::new(&clock, 10, 200);
    for (workload, device) in [
        (Workload { prompt: 64, output: 512 }, ChosenDevice::Cpu),
        (Workload { prompt: 65_536, output: 16 }, ChosenDevice::Gpu),
    ] {
        assert_eq!(choose(&cache, &key("a"), workload, &mut bench, &clock, is_full).unwrap().device, device);
    }
    assert_eq!(bench.asked, PROBE, "one probe");
}

#[test]
fn regression_a_result_under_high_load_before_or_after_the_cpu_is_used_and_not_kept() {
    // regression: a load that began during the CPU's measurement was not seen.
    let (dir, clock) = (tempfile::tempdir().unwrap(), FakeClock::default());
    let cache = cache_in(&dir);
    for (loads, kept) in [
        ([Some(0.26), Some(0.1)], false),
        ([Some(0.1), Some(0.26)], false),
        ([None, Some(0.26)], false),
        ([Some(0.1), Some(0.25)], true),
        ([None, None], true),
    ] {
        cache.forget(&key("a")).unwrap();
        let mut bench = Bench::new(&cache, &clock, 50);
        bench.loads = loads;
        assert_eq!(run(&cache, &clock, &mut bench).device, ChosenDevice::Gpu);
        let entry = cache.get(&key("a"));
        assert_eq!(entry.is_some(), kept, "{loads:?}");
        if let Some(entry) = entry {
            assert_eq!(entry.measured.unwrap().cpu_load, loads[1], "the higher one");
        }
    }
}

#[test]
fn a_rate_nobody_can_use_is_not_kept() {
    let (dir, clock) = (tempfile::tempdir().unwrap(), FakeClock::default());
    let cache = cache_in(&dir);
    assert_eq!(run(&cache, &clock, &mut Bench::new(&cache, &clock, 0)).device, ChosenDevice::Cpu);
    assert_eq!(cache.get(&key("a")), None);
}

#[test]
fn regression_a_full_gpu_gives_the_cpu_for_a_day_and_then_another_probe() {
    // regression: it was off for good.
    for while_loading in [true, false] {
        let (dir, clock) = (tempfile::tempdir().unwrap(), FakeClock::default());
        let cache = cache_in(&dir);
        let mut bench = Bench::new(&cache, &clock, 50);
        if while_loading {
            bench.gpu_load_error = Some(FULL);
        } else {
            bench.gpu.fails = Some(FULL);
        }
        let now = run(&cache, &clock, &mut bench);
        assert_eq!((now.device, now.reason.as_str()), (ChosenDevice::Cpu, "the GPU failed: out of memory"));
        assert!(!bench.marker.exists(), "an error is not a crash");
        let next = run(&cache, &clock, &mut bench);
        assert_eq!((next.device, next.reason.as_str()), (ChosenDevice::Cpu, "GPU failed before: out of memory"));
        assert!(next.from_cache && next.rates.is_none());
        assert_eq!(bench.asked, PROBE, "one probe");

        a_day_passes(&cache, &key("a"));
        let later = run(&cache, &clock, &mut Bench::new(&cache, &clock, 50));
        assert!(later.device == ChosenDevice::Gpu && !later.from_cache, "{later:?}");
    }
}

#[test]
fn regression_a_measured_gpu_that_is_full_once_comes_back_without_a_probe() {
    // regression: the failure replaced the speeds.
    let (dir, clock) = (tempfile::tempdir().unwrap(), FakeClock::default());
    let cache = cache_in(&dir);
    let mut bench = Bench::new(&cache, &clock, 50);
    let measured = run(&cache, &clock, &mut bench);
    let refused = on_gpu(&cache, &key("a"), is_full, || -> Result<()> { bail!(FULL) }).unwrap_err();
    assert_eq!(refused.reason, "the GPU failed: out of memory");
    assert_eq!(run(&cache, &clock, &mut bench).reason, "GPU failed before: out of memory");
    a_day_passes(&cache, &key("a"));
    assert_eq!(run(&cache, &clock, &mut bench), Outcome { from_cache: true, ..measured });
    assert_eq!(bench.asked, PROBE, "one probe");
}

#[test]
fn regression_an_error_that_is_no_fault_of_the_gpu_is_for_this_load_alone() {
    // regression: a driver that took too long to open, or a read error, kept the GPU off for good.
    let (dir, clock) = (tempfile::tempdir().unwrap(), FakeClock::default());
    let cache = cache_in(&dir);
    let mut bench = Bench::new(&cache, &clock, 50);
    bench.gpu_load_error = Some("a read error");
    let now = run(&cache, &clock, &mut bench);
    assert_eq!((now.device, now.reason.as_str()), (ChosenDevice::Cpu, "the GPU failed: a read error"));
    assert_eq!(cache.get(&key("a")), None);
    bench.gpu_load_error = None;
    let measured = run(&cache, &clock, &mut bench);
    assert_eq!(measured.device, ChosenDevice::Gpu);

    on_gpu(&cache, &key("a"), is_full, || -> Result<()> { bail!("a read error") }).unwrap_err();
    assert_eq!(run(&cache, &clock, &mut bench), Outcome { from_cache: true, ..measured });
}

#[test]
fn a_cpu_that_fails_is_an_error_and_never_touches_the_gpu() {
    let (dir, clock) = (tempfile::tempdir().unwrap(), FakeClock::default());
    let cache = cache_in(&dir);
    let mut bench = Bench::new(&cache, &clock, 50);
    bench.cpu.fails = Some("a damaged model");
    assert!(choose(&cache, &key("a"), Workload::default(), &mut bench, &clock, is_full).is_err());
    assert_eq!(bench.asked, PROBE[..2]);
}

#[test]
fn a_crash_overrides_a_measured_win_until_it_is_forgotten() {
    let (dir, clock) = (tempfile::tempdir().unwrap(), FakeClock::default());
    let cache = cache_in(&dir);
    let mut bench = Bench::new(&cache, &clock, 50);
    assert_eq!(run(&cache, &clock, &mut bench).device, ChosenDevice::Gpu);
    // Later loads on the GPU ended their process.
    std::fs::write(&bench.marker, "0 1").unwrap();
    assert_eq!(run(&cache, &clock, &mut bench).device, ChosenDevice::Gpu, "once may be Ctrl-C");
    std::fs::write(&bench.marker, "1 1").unwrap();
    let crashed = |after: Outcome| {
        assert_eq!(after.device, ChosenDevice::Cpu);
        assert_eq!(after.reason, "GPU failed before: the last two attempts ended the process");
    };
    crashed(run(&cache, &clock, &mut bench));
    a_day_passes(&cache, &key("a"));
    crashed(run(&cache, &clock, &mut bench));
    cache.forget(&key("a")).unwrap();
    assert_eq!(run(&cache, &clock, &mut bench).device, ChosenDevice::Gpu);
}

#[test]
fn regression_an_interrupted_probe_runs_again_and_an_error_resets_the_count() {
    for error in [None, Some(FULL)] {
        let (dir, clock) = (tempfile::tempdir().unwrap(), FakeClock::default());
        let cache = cache_in(&dir);
        let mut bench = Bench::new(&cache, &clock, 50);
        bench.gpu_load_error = error;
        std::fs::write(&bench.marker, "0 1").unwrap();
        let outcome = run(&cache, &clock, &mut bench);
        assert!(!outcome.from_cache);
        assert_eq!(outcome.device == ChosenDevice::Gpu, error.is_none());
        // The interruption's own marker is still there while the CPU is measured.
        assert_eq!(bench.asked, PROBE.map(|(call, _)| (call, true)));
        assert!(!bench.marker.exists());
    }
}

#[test]
fn while_another_bfi_tries_the_key_only_the_cache_can_say_gpu() {
    let (dir, clock) = (tempfile::tempdir().unwrap(), FakeClock::default());
    let (cache, other) = (cache_in(&dir), cache_in(&dir));
    let mut bench = Bench::new(&cache, &clock, 50);
    let work = other.begin_gpu_work(&key("a")).unwrap();
    let outcome = run(&cache, &clock, &mut bench);
    assert_eq!((outcome.device, bench.asked.len()), (ChosenDevice::Cpu, 0));
    assert_eq!(cache.get(&key("a")), None);
    drop(work);
    assert_eq!(run(&cache, &clock, &mut bench).device, ChosenDevice::Gpu);
    let _loading = other.begin_gpu_work(&key("a")).unwrap();
    assert_eq!(run(&cache, &clock, &mut bench).device, ChosenDevice::Gpu, "the rates are known");
    let busy = on_gpu(&cache, &key("a"), is_full, || Ok(())).unwrap_err();
    assert_eq!(busy.reason, "another bfi is starting on the GPU");
}

#[test]
fn regression_only_one_process_measures_at_a_time() {
    // regression: two probes measured each other, and both kept what they found.
    let (dir, clock) = (tempfile::tempdir().unwrap(), FakeClock::default());
    let (cache, other) = (cache_in(&dir), cache_in(&dir));
    let mut bench = Bench::new(&cache, &clock, 50);
    let probing = other.lock_probe().unwrap();
    let outcome = run(&cache, &clock, &mut bench);
    assert_eq!((outcome.device, outcome.reason.as_str()), (ChosenDevice::Cpu, "not measured: another bfi is still measuring"));
    assert!(bench.asked.is_empty() && cache.get(&key("a")).is_none());
    drop(probing);
    assert_eq!(run(&cache, &clock, &mut bench).device, ChosenDevice::Gpu);
}

#[test]
fn regression_a_probe_that_waited_takes_the_answer_of_the_one_before() {
    let dir = tempfile::tempdir().unwrap();
    let (mut cache, other) = (cache_in(&dir), cache_in(&dir));
    cache.waits.probe = Duration::from_secs(60);
    let probing = other.lock_probe().unwrap();
    let rate = |rate| Rates { prefill: rate, decode: rate };
    std::thread::scope(|s| {
        let waiting = s.spawn(|| {
            let clock = FakeClock::default();
            let mut bench = Bench::new(&cache, &clock, 50);
            (run(&cache, &clock, &mut bench).reason, bench.asked.len())
        });
        std::thread::sleep(Duration::from_millis(100));
        other.record(&key("a"), ProbeRates { cpu: rate(1.0), gpu: rate(3.0) }, None).unwrap();
        drop(probing);
        assert_eq!(waiting.join().unwrap(), ("probe: 3.0x faster than CPU".to_string(), 0));
    });
}

#[test]
fn regression_two_crashes_on_the_adapter_request_stop_it_for_a_day() {
    // regression: it ran before any marker, so a driver that crashed on it did so at every start.
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    let marker = cache.marker_path(&DeviceKey::adapter());
    let ask = || on_adapter(&cache, || Ok(marker.exists()));
    let refused = || ask().unwrap_err().to_string();
    assert!(ask().unwrap(), "marked while it runs");
    assert!(!marker.exists());

    std::fs::write(&marker, "0 1").unwrap();
    assert!(ask().unwrap(), "once may be Ctrl-C");
    std::fs::write(&marker, "1 1").unwrap();
    for _ in 0..2 {
        assert_eq!(refused(), "GPU failed before: the last two attempts ended the process");
    }
    a_day_passes(&cache, &DeviceKey::adapter());
    assert!(ask().unwrap(), "no key change can end it");

    std::fs::write(&marker, "1 1").unwrap();
    refused();
    cache.forget_once(&DeviceKey::adapter()).unwrap();
    assert!(ask().unwrap());
}

#[test]
fn an_adapter_request_that_fails_is_an_error_and_nothing_is_kept() {
    let dir = tempfile::tempdir().unwrap();
    let cache = cache_in(&dir);
    let refused = on_adapter(&cache, || -> Result<()> { bail!("no adapter") }).unwrap_err();
    assert_eq!(refused.to_string(), "no adapter");
    assert!(cache.get(&DeviceKey::adapter()).is_none() && !cache.marker_path(&DeviceKey::adapter()).exists());
}
