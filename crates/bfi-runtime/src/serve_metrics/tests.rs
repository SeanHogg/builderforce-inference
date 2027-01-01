use super::*;

fn metrics(first: Option<f64>) -> ServeMetrics {
    ServeMetrics {
        load_ms: 12.34567,
        first_token_ms: first,
        decode_tokens_per_sec: 41.5,
        total_ms: 250.0,
        resident_bytes: 4096,
        held_bytes: 5120,
        draft_bytes: 1024,
        cache_hit: true,
        prompt_tokens: 7,
        completion_tokens: 3,
        forwarded_prompt_tokens: Some(5),
        queue_ms: None,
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
            "decodeTokensPerSec": 41.5, "totalMs": 250.0, "residentBytes": 4096,
            "heldBytes": 5120, "draftBytes": 1024, "cacheHit": true,
            "promptTokens": 7, "completionTokens": 3,
            "forwardedPromptTokens": 5, "cachedPromptTokens": 2, "model": "m",
            "device": null, "gpuBusyMs": null, "gpuPeakBytes": null
        })
    );
    assert!(v.get("queueMs").is_none(), "no wait was measured: {v}");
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
            "loadMs": 0.0, "firstTokenMs": 80.0, "decodeTokensPerSec": 60.0, "totalMs": 130.0,
            "cacheHit": true, "promptTokens": 7, "completionTokens": 3,
            "device": null, "gpuBusyMs": null, "gpuPeakBytes": null
        })
    );
    let none = timings_json(12.0, &GenerationTiming { first_token_ms: None, ..run }, RunDevice::default());
    assert!(none.get("firstTokenMs").is_none(), "{none}");
}

#[test]
fn regression_forwarded_and_cached_prompt_tokens_sum_to_the_prompt() {
    let run = GenerationTiming { prompt_tokens: 7, generated: 3, first_token_ms: Some(80.0), decode_secs: 0.05, total_secs: 0.13, cache_hit: false, unforwarded: 0 };
    // No cache hit: every prompt token was forwarded.
    let v = served_timings_json(0.0, &run, RunDevice::default(), Some(1.25), Some(7));
    assert_eq!(
        (&v["forwardedPromptTokens"], &v["cachedPromptTokens"], &v["promptTokens"], &v["cacheHit"]),
        (&json!(7), &json!(0), &json!(7), &json!(false)),
        "{v}"
    );
    assert_eq!(v["queueMs"], 1.25, "{v}");
    // A partial hit: 5 of 7 prompt tokens came from the prefix cache.
    let v = served_timings_json(0.0, &GenerationTiming { cache_hit: true, ..run }, RunDevice::default(), None, Some(2));
    assert_eq!((&v["forwardedPromptTokens"], &v["cachedPromptTokens"], &v["cacheHit"]), (&json!(2), &json!(5), &json!(true)), "{v}");
    assert_eq!(
        v["forwardedPromptTokens"].as_u64().unwrap() + v["cachedPromptTokens"].as_u64().unwrap(),
        v["promptTokens"].as_u64().unwrap(),
        "{v}"
    );
    assert!(v.get("queueMs").is_none(), "an unmeasured wait is left out: {v}");
}

#[test]
fn regression_the_prompt_split_is_left_out_when_the_forwarded_count_was_not_measured() {
    let run = GenerationTiming { prompt_tokens: 7, generated: 3, first_token_ms: Some(80.0), decode_secs: 0.05, total_secs: 0.13, cache_hit: true, unforwarded: 0 };
    let v = served_timings_json(0.0, &run, RunDevice::default(), Some(0.5), None);
    assert!(v.get("forwardedPromptTokens").is_none() && v.get("cachedPromptTokens").is_none(), "{v}");
    assert_eq!(metrics(None).cached_prompt_tokens(), Some(2), "7 prompt tokens, 5 forwarded");
    assert_eq!(ServeMetrics { forwarded_prompt_tokens: None, ..metrics(None) }.cached_prompt_tokens(), None);
}

#[test]
fn regression_held_and_draft_bytes_follow_the_engines_held_memory_definition() {
    // No draft: all held memory is resident, draftBytes 0.
    let without = ServeMetrics { held_bytes: 4096, draft_bytes: 0, ..metrics(None) };
    let v = without.to_json(&[]);
    assert_eq!((&v["residentBytes"], &v["heldBytes"], &v["draftBytes"]), (&json!(4096), &json!(4096), &json!(0)), "{v}");
    // A draft present: it holds its weights and K/V beside the resident bytes.
    let with = ServeMetrics { held_bytes: 4096 + 1024, draft_bytes: 1024, ..without };
    let v = with.to_json(&[]);
    assert_eq!((&v["residentBytes"], &v["heldBytes"], &v["draftBytes"]), (&json!(4096), &json!(5120), &json!(1024)), "{v}");
}

#[test]
fn regression_total_ms_covers_the_whole_call_and_the_clock_stays_the_one_clock() {
    let run = GenerationTiming { prompt_tokens: 7, generated: 3, first_token_ms: Some(80.0), decode_secs: 0.05, total_secs: 0.13, cache_hit: true, unforwarded: 0 };
    let v = served_timings_json(2.5, &run, RunDevice::default(), Some(1.0), Some(7));
    let total_ms = v["totalMs"].as_f64().unwrap();
    assert_eq!(total_ms, 130.0, "prefill + decode + the work after the loop: {v}");
    assert!(v["firstTokenMs"].as_f64().unwrap() <= total_ms, "the first token is inside the call: {v}");
    assert!(v["queueMs"].as_f64().unwrap() <= v["loadMs"].as_f64().unwrap() + total_ms, "the queue is before, not inside, the work: {v}");
    // The clock measures in seconds; totalMs is that measure, nothing re-timed.
    let m = metrics(Some(80.0));
    assert_eq!(m.to_json(&[])["totalMs"], 250.0);
    let none = GenerationTiming { first_token_ms: None, total_secs: 0.5, ..run };
    assert_eq!(timings_json(0.0, &none, RunDevice::default())["totalMs"], 500.0, "an empty generation still ran the whole call");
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
