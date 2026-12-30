use super::*;

fn metrics(first: Option<f64>) -> ServeMetrics {
    ServeMetrics {
        load_ms: 12.34567,
        first_token_ms: first,
        decode_tokens_per_sec: 41.5,
        resident_bytes: 4096,
        cache_hit: true,
        prompt_tokens: 7,
        completion_tokens: 3,
        device: RunDevice::default(),
    }
}

#[test]
fn the_json_carries_every_required_serve_key() {
    let v = metrics(Some(80.0)).to_json(&[("model", json!("m"))]);
    for key in SERVE_METRIC_KEYS {
        assert!(v.get(*key).is_some(), "missing {key}: {v}");
    }
    assert_eq!(
        v,
        json!({
            "engine": "bfi", "host": "bfi", "loadMs": 12.346, "firstTokenMs": 80.0,
            "decodeTokensPerSec": 41.5, "residentBytes": 4096, "cacheHit": true,
            "promptTokens": 7, "completionTokens": 3, "model": "m",
            "device": null, "gpuBusyMs": null, "gpuPeakBytes": null
        })
    );
}

#[test]
fn regression_the_metrics_and_the_served_timings_carry_the_same_device_keys() {
    let report = crate::DeviceReport { device: "vulkan".into(), adapter: None, reason: None, features: Vec::new() };
    let device = RunDevice::new(&report, crate::DeviceUsage { gpu_busy_ms: Some(2.5), gpu_peak_bytes: Some(1024) });
    let served = timings_json(0.0, &GenerationTiming::default(), device);
    let printed = ServeMetrics { device, ..metrics(None) }.to_json(&[]);
    for v in [served, printed] {
        assert_eq!((&v["device"], &v["gpuBusyMs"], &v["gpuPeakBytes"]), (&json!("vulkan"), &json!(2.5), &json!(1024)), "{v}");
    }
}

#[test]
fn regression_first_token_ms_is_left_out_when_nothing_was_generated() {
    let v = metrics(None).to_json(&[]);
    assert!(v.get("firstTokenMs").is_none(), "{v}");
    assert_eq!(v["engine"], "bfi");
}

#[test]
fn regression_the_decode_rate_counts_every_forward_in_the_window() {
    let run = GenerationTiming {
        prompt_tokens: 4,
        generated: 11,
        first_token_ms: Some(5.0),
        decode_secs: 0.5,
        total_secs: 0.505,
        cache_hit: false,
        unforwarded: 0,
    };
    // All 11 forwards sit between the first token chosen and the last one's forward.
    assert_eq!(run.decode_tokens_per_sec(), 22.0);
    assert_eq!(GenerationTiming { generated: 0, decode_secs: 0.0, ..run }.decode_tokens_per_sec(), 0.0);
    assert_eq!(GenerationTiming { generated: 1, decode_secs: 0.0, ..run }.decode_tokens_per_sec(), 0.0, "an empty window");
    assert_eq!(run.prefill_secs(), 0.005);
    assert_eq!(run.prefill_tokens_per_sec(), 4.0 / 0.005);
    assert_eq!(GenerationTiming { first_token_ms: None, ..run }.prefill_secs(), 0.505);
}

#[test]
fn decode_forwards_and_tokens_per_sec_are_the_one_rate_definition() {
    assert_eq!(decode_forwards(128), 128);
    assert_eq!(decode_forwards(2), 2);
    assert_eq!(decode_forwards(1), 0, "reported before its forward: an empty window");
    assert_eq!(decode_forwards(0), 0);
    assert_eq!(tokens_per_sec(32, 0.5), 64.0);
    assert_eq!(tokens_per_sec(0, 0.0), 0.0);
}

#[test]
fn regression_one_mark_with_three_generated_is_zero_not_a_billion_tokens_per_sec() {
    // The streamed route once marked on text: a held-back UTF-8 tail left one mark, so
    // the window was 0 s while 3 tokens were generated.
    let mut clock = GenerationClock::start(0);
    clock.mark_token();
    let t = clock.stop(4, 3, 0, 4);
    assert_eq!(t.decode_secs, 0.0);
    assert_eq!(t.decode_tokens_per_sec(), 0.0);
    assert_eq!(tokens_per_sec(3, 0.0), 0.0);
    assert_eq!(tokens_per_sec(3, -1.0), 0.0);
    assert_eq!(tokens_per_sec(3, f64::NAN), 0.0);
    assert_eq!(GenerationTiming { prompt_tokens: 0, first_token_ms: Some(0.0), ..t }.prefill_tokens_per_sec(), 0.0);
}

#[test]
fn served_timings_carry_the_serve_timing_keys() {
    let run = GenerationTiming { prompt_tokens: 7, generated: 3, first_token_ms: Some(80.0), decode_secs: 0.05, total_secs: 0.13, cache_hit: true, unforwarded: 0 };
    assert_eq!(
        timings_json(0.0, &run, RunDevice::default()),
        json!({
            "loadMs": 0.0, "firstTokenMs": 80.0, "decodeTokensPerSec": 60.0,
            "cacheHit": true, "promptTokens": 7, "completionTokens": 3,
            "device": null, "gpuBusyMs": null, "gpuPeakBytes": null
        })
    );
    let none = timings_json(12.0, &GenerationTiming { first_token_ms: None, ..run }, RunDevice::default());
    assert!(none.get("firstTokenMs").is_none(), "{none}");
}

#[test]
fn the_clock_measures_first_token_and_decode_from_its_marks() {
    let t0 = Instant::now();
    let at = |ms: u64| t0 + std::time::Duration::from_millis(ms);
    let marks = Marks { start: t0, first: Some(at(20)), last: Some(at(100)), end: at(120) };
    let t = GenerationTiming::of(marks, 8, 3, 8);
    assert!((t.first_token_ms.unwrap() - 20.0).abs() < 1e-6, "{t:?}");
    // The window closes at the last token, not at the end of the call.
    assert!((t.decode_secs - 0.08).abs() < 1e-9 && (t.total_secs - 0.12).abs() < 1e-9, "{t:?}");
    assert!(!t.cache_hit, "every prompt token was forwarded");
    let none = GenerationTiming::of(Marks { first: None, last: None, ..marks }, 8, 0, 8);
    assert_eq!((none.first_token_ms, none.decode_secs), (None, 0.0));
}

#[test]
fn regression_a_cache_hit_is_fewer_tokens_forwarded_than_the_prompt_has() {
    assert!(cache_hit(10, 2));
    assert!(!cache_hit(10, 10));
    assert!(!cache_hit(0, 0), "an empty prompt is not a hit");
    let mut clock = GenerationClock::start(100);
    clock.mark_token();
    let first = clock.first;
    assert_eq!(clock.last, first, "one mark opens and closes the window");
    clock.mark_token();
    assert_eq!(clock.first, first, "only the first mark opens the window");
    assert!(clock.last >= first, "the latest mark closes it");
    assert!(clock.stop(10, 1, 0, 103).cache_hit, "3 of 10 forwarded");
}

#[test]
fn regression_a_tool_stop_run_counts_the_forwards_it_ran_not_the_tokens_it_made() {
    // 4 tokens, the last a completed tool call appended without a forward: 3 forwards
    // sit in the window, so 3 / 0.5 s, not 4 / 0.5 s.
    let run = GenerationTiming {
        prompt_tokens: 4,
        generated: 4,
        first_token_ms: Some(5.0),
        decode_secs: 0.5,
        total_secs: 0.505,
        cache_hit: false,
        unforwarded: 1,
    };
    assert_eq!(run.window_forwards(), 3);
    assert_eq!(run.decode_tokens_per_sec(), 6.0);
    assert_eq!(GenerationTiming { unforwarded: 0, ..run }.decode_tokens_per_sec(), 8.0);
    let mut clock = GenerationClock::start(0);
    clock.mark_token();
    assert_eq!(clock.stop(4, 4, 1, 4).unforwarded, 1, "the clock carries what the engine reports");
}
