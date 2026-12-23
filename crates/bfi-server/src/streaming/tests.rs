use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use axum::http::StatusCode;
use http_body_util::BodyExt;
use parking_lot::Mutex;

use super::wire::tests::{frames, text_of, WIRES};
use super::*;

/// Long enough for a loaded test machine, short enough that a hang fails the test.
const PATIENCE: Duration = Duration::from_secs(10);

async fn next_frame(body: &mut Body) -> Option<String> {
    let frame = body.frame().await?.expect("ok").into_data().expect("data");
    Some(String::from_utf8(frame.to_vec()).unwrap())
}

pub(crate) async fn body_text(res: Response) -> String {
    String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap()
}

/// Wait on a std barrier without blocking the runtime.
async fn wait(gate: &Arc<Barrier>) {
    let g = Arc::clone(gate);
    tokio::task::spawn_blocking(move || g.wait()).await.unwrap();
}

#[tokio::test]
async fn the_first_frame_is_readable_while_the_generation_runs() {
    let gate = Arc::new(Barrier::new(2));
    let g = Arc::clone(&gate);
    let res = respond_with(Wire::OllamaGenerate, move |emit| {
        emit.model("m");
        let _ = emit.text("first");
        g.wait(); // the generation is still running until the test has read the frame
        let _ = emit.text(" second");
        Ok(Usage { prompt_tokens: 3, completion_tokens: 2 })
    })
    .await;
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(res.headers()[header::CONTENT_TYPE], "application/x-ndjson");
    let mut body = res.into_body();
    let first = next_frame(&mut body).await.expect("a frame");
    assert!(first.contains("first"), "{first}");
    gate.wait();
    let mut rest = String::new();
    while let Some(f) = next_frame(&mut body).await {
        rest.push_str(&f);
    }
    let all = format!("{first}{rest}");
    assert_eq!(text_of(Wire::OllamaGenerate, &frames(Wire::OllamaGenerate, &all)), "first second");
    assert!(rest.contains("\"eval_count\":2"), "{rest}");
}

#[tokio::test(flavor = "multi_thread")]
async fn regression_the_first_frame_arrives_within_a_deadline_while_the_generation_waits() {
    tokio::time::timeout(PATIENCE, async {
        let gate = Arc::new(Barrier::new(2));
        let g = Arc::clone(&gate);
        let res = respond_with(Wire::OpenAiChat, move |emit| {
            emit.model("m");
            let _ = emit.text("first");
            g.wait();
            Ok(Usage::default())
        })
        .await;
        let mut body = res.into_body();
        let first = next_frame(&mut body).await.expect("a frame before the generation ends");
        assert!(first.contains("first"), "{first}");
        wait(&gate).await;
    })
    .await
    .expect("a regression fails here instead of hanging");
}

#[tokio::test]
async fn a_client_that_hangs_up_stops_the_generation() {
    let generated = Arc::new(AtomicUsize::new(0));
    let n = Arc::clone(&generated);
    // Edited in 837e161: a oneshot says when the generation has returned, instead of a
    // 500 ms sleep that could not prove it.
    let (done, done_rx) = oneshot::channel();
    let res = respond_with(Wire::OpenAiChat, move |emit| {
        emit.model("m");
        for _ in 0..10_000 {
            n.fetch_add(1, Ordering::SeqCst);
            if emit.text("tok").is_break() {
                break;
            }
        }
        let _ = done.send(());
        Ok(Usage::default())
    })
    .await;
    let mut body = res.into_body();
    assert!(next_frame(&mut body).await.is_some());
    drop(body); // the client hangs up
    tokio::time::timeout(PATIENCE, done_rx).await.expect("the generation returns").unwrap();
    let made = generated.load(Ordering::SeqCst);
    assert!(made < 10_000, "the generation must stop once nobody reads it: {made} pieces");
    assert!(made <= BUFFERED_FRAMES + 3, "at most a channel's worth past the hang-up: {made}");
}

/// A generator of up to 10,000 pieces that stops on `Break`, holding `engine` while it
/// runs (as the real one holds the engine mutex), and says when it has returned.
fn long_generation(
    engine: Arc<Mutex<()>>,
    made: Arc<AtomicUsize>,
    done: oneshot::Sender<()>,
) -> impl FnOnce(&mut Emit) -> Result<Usage, ApiError> + Send + 'static {
    move |emit| {
        let held = engine.lock();
        emit.model("m");
        for _ in 0..10_000 {
            made.fetch_add(1, Ordering::SeqCst);
            if emit.text("tok").is_break() {
                break;
            }
        }
        drop(held);
        let _ = done.send(());
        Ok(Usage::default())
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn regression_a_client_that_stops_reading_releases_the_engine() {
    let (engine, made) = (Arc::new(Mutex::new(())), Arc::new(AtomicUsize::new(0)));
    let (done, done_rx) = oneshot::channel();
    let generate = long_generation(Arc::clone(&engine), Arc::clone(&made), done);
    let res = respond_within(Wire::OpenAiChat, Duration::from_millis(100), generate).await;
    let _connected_but_not_reading = res.into_body();
    tokio::time::timeout(PATIENCE, done_rx).await.expect("the generation gives up on the reader").unwrap();
    assert!(engine.try_lock().is_some(), "other requests can take the engine");
    let made = made.load(Ordering::SeqCst);
    assert!(made <= BUFFERED_FRAMES + 3, "stopped once the channel was full: {made}");
}

#[test]
fn regression_a_send_needs_no_runtime_and_a_closed_or_stuck_client_is_closed() {
    // No tokio runtime here: a server shutting down has dropped the receiver, and a
    // send must say "closed", not panic on a timer that is gone.
    let (tx, rx) = mpsc::channel(1);
    drop(rx);
    assert!(!deliver(&tx, "x".into(), Duration::from_secs(5)));
    let (tx, _rx) = mpsc::channel(1);
    assert!(deliver(&tx, "first".into(), Duration::from_millis(10)));
    let t0 = Instant::now();
    assert!(!deliver(&tx, "stuck".into(), Duration::from_millis(30)), "a full channel past the deadline is closed");
    assert!(t0.elapsed() >= Duration::from_millis(30));
}

#[tokio::test(flavor = "multi_thread")]
async fn regression_a_client_gone_before_the_first_frame_stops_the_generation_at_its_first_text() {
    let gate = Arc::new(Barrier::new(2));
    let g = Arc::clone(&gate);
    let (done, done_rx) = oneshot::channel();
    let (entered, entered_rx) = oneshot::channel();
    let task = tokio::spawn(respond_with(Wire::Anthropic, move |emit| {
        emit.model("m");
        let _ = entered.send(());
        g.wait(); // still prefilling when the client leaves
        let flow = emit.event(TextEvent::Prompt(5));
        let text = emit.text("late");
        let _ = done.send((flow, text));
        Ok(Usage::default())
    }));
    tokio::time::timeout(PATIENCE, entered_rx).await.expect("the generation starts").unwrap();
    task.abort(); // the client hangs up: axum drops the handler future
    assert!(task.await.unwrap_err().is_cancelled());
    wait(&gate).await;
    let (flow, text) = tokio::time::timeout(PATIENCE, done_rx).await.expect("the generation returns").unwrap();
    assert!(flow.is_break(), "the processed prompt already sees the client gone");
    assert!(text.is_break());
}

#[tokio::test]
async fn a_failure_before_any_text_is_an_error_status_not_a_stream() {
    for wire in WIRES {
        let res = respond_with(wire, |emit| {
            emit.model("m");
            Err(ApiError::Generate("context_exceeded: prompt too long".into()))
        })
        .await;
        assert_eq!(res.status(), StatusCode::INTERNAL_SERVER_ERROR, "{wire:?}");
        assert_ne!(res.headers()[header::CONTENT_TYPE], "text/event-stream");
    }
}

#[tokio::test]
async fn a_failure_after_text_ends_the_stream_with_an_error_frame() {
    let res = respond_with(Wire::OpenAiChat, |emit| {
        emit.model("m");
        let _ = emit.text("partial");
        Err(ApiError::Generate("boom".into()))
    })
    .await;
    assert_eq!(res.status(), StatusCode::OK);
    let f = frames(Wire::OpenAiChat, &body_text(res).await);
    assert_eq!(text_of(Wire::OpenAiChat, &f), "partial");
    assert_eq!(f.last().unwrap()["error"]["type"], "server_error");
}

#[tokio::test]
async fn an_empty_generation_still_streams_its_start_and_end() {
    let res = respond_with(Wire::Anthropic, |emit| {
        emit.model("m");
        Ok(Usage { prompt_tokens: 4, completion_tokens: 0 })
    })
    .await;
    assert_eq!(res.status(), StatusCode::OK);
    let body = body_text(res).await;
    assert!(body.starts_with("event: message_start\n"), "{body}");
    assert!(body.contains("event: message_stop\n"));
}

#[tokio::test]
async fn regression_the_prompt_length_reaches_the_first_frame() {
    let res = respond_with(Wire::Anthropic, |emit| {
        emit.model("m");
        let _ = emit.event(TextEvent::Prompt(9));
        let _ = emit.event(TextEvent::Text("hi"));
        Ok(Usage { prompt_tokens: 9, completion_tokens: 1 })
    })
    .await;
    let start = frames(Wire::Anthropic, &body_text(res).await).remove(0);
    assert_eq!(start["message"]["usage"]["input_tokens"], 9);
}

/// Assert that `res` carries the same frames (but for `created`) as a live stream of
/// `text` from model "m".
pub(crate) async fn same_frames_as_a_live_stream(wire: Wire, res: Response, text: &str, usage: Usage) {
    assert_eq!(res.headers()[header::CONTENT_TYPE], wire.content_type());
    let piece = text.to_string();
    let live = respond_with(wire, move |emit| {
        emit.model("m");
        let _ = emit.event(TextEvent::Prompt(usage.prompt_tokens));
        let _ = emit.text(&piece);
        Ok(usage)
    })
    .await;
    let strip = |mut v: serde_json::Value| {
        if let Some(o) = v.as_object_mut() {
            o.remove("created");
        }
        v
    };
    let live: Vec<_> = frames(wire, &body_text(live).await).into_iter().map(strip).collect();
    let got: Vec<_> = frames(wire, &body_text(res).await).into_iter().map(strip).collect();
    assert_eq!(got, live, "{wire:?}");
}

#[tokio::test]
async fn a_whole_stream_is_the_same_shape_as_a_live_one() {
    for wire in WIRES {
        let usage = Usage { prompt_tokens: 6, completion_tokens: 2 };
        let whole = (stream_headers(wire.content_type()), wire.whole("m", "hello", usage)).into_response();
        same_frames_as_a_live_stream(wire, whole, "hello", usage).await;
    }
}

#[tokio::test]
async fn a_stream_that_cannot_start_gets_its_error_status() {
    use tower::ServiceExt;
    let requests = [
        ("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#),
        ("/v1/completions", r#"{"prompt":"hi","stream":true}"#),
        ("/v1/messages", r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#),
        ("/api/chat", r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#),
        ("/api/generate", r#"{"prompt":"hi","stream":true}"#),
    ];
    for (uri, body) in requests {
        let app = crate::router(AppState::new(crate::ServerConfig::default()));
        let req = axum::http::Request::post(uri).header("content-type", "application/json").body(Body::from(body)).unwrap();
        let res = app.oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE, "{uri}: no model is a status, not a stream");
    }
}

#[test]
fn a_raw_prompt_is_sent_as_is_and_chat_uses_the_template() {
    assert_eq!(Prompt::Raw("x <y>".into()).render(Some("ignored")), "x <y>");
    let msgs = vec![ChatMessage { role: "user".into(), content: "hi".into() }];
    assert_eq!(Prompt::Chat(msgs.clone()).render(None), render_prompt(None, &msgs));
}
