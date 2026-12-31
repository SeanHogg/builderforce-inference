use super::*;

#[test]
fn regression_small_qwen_reserves_once_after_abort_and_context_checks() {
    let make = |params, group: usize| {
        let model = Toy {
            ctx: 512, recurrent: false, forwarded: Arc::new(AtomicUsize::new(0)), vocab: V, skew: None,
        };
        Runner::Cpu(Session::try_new(Box::new(model), params).unwrap(), group.into())
    };
    let rows = |m: &Runner| match m {
        Runner::Cpu(s, _) => s.state().host().unwrap().k[0].shape[0],
        #[cfg(feature = "webgpu")]
        Runner::Gpu(_) => unreachable!(),
    };
    let ids = prompt(300, 2);
    let mut baseline = make(600_000_000, 4);
    let expected = block_on(prefill(&mut baseline, &ids, &TestHost, &|| false)).unwrap();
    assert_eq!(rows(&baseline), 512);
    let mut bigger = make(1_700_000_000, 16);
    block_on(prefill(&mut bigger, &ids, &TestHost, &|| false)).unwrap();
    assert_eq!(rows(&bigger), 512);
    for group in [16, 32] {
        let mut m = make(600_000_000, group);
        let err = block_on(prefill(&mut m, &ids, &TestHost, &|| true)).unwrap_err();
        assert_eq!(err.kind, Kind::Aborted);
        assert_eq!(rows(&m), 256);
        let err = block_on(prefill(&mut m, &prompt(513, 2), &TestHost, &|| false)).unwrap_err();
        assert_eq!(err.kind, Kind::ContextExceeded);
        assert_eq!((m.n_past(), rows(&m)), (0, 256));
        let polls = std::cell::Cell::new(0);
        let cancel_at_boundary = || {
            polls.set(polls.get() + 1);
            polls.get() == 256 / group + 1
        };
        let err = block_on(prefill(&mut m, &ids, &TestHost, &cancel_at_boundary)).unwrap_err();
        assert_eq!(err.kind, Kind::Aborted);
        assert_eq!((m.n_past(), rows(&m)), (256, 256));
        // Resuming from 256 must use the ordinary growth path.
        block_on(prefill(&mut m, &ids[256..], &TestHost, &|| false)).unwrap();
        assert_eq!((m.n_past(), rows(&m)), (300, 512));
        let mut tail = make(600_000_000, group);
        block_on(prefill(&mut tail, &ids[..257], &TestHost, &|| false)).unwrap();
        assert_eq!(rows(&tail), 273);
        let mut m = make(600_000_000, group);
        let logits = block_on(prefill(&mut m, &ids, &TestHost, &|| false)).unwrap();
        assert_eq!(logits, expected);
        assert_eq!(rows(&m), 316);
        for _ in 0..16 {
            block_on(m.logits(&[1], &TestHost)).unwrap();
        }
        assert_eq!((m.n_past(), rows(&m)), (316, 316));
        block_on(m.logits(&[1], &TestHost)).unwrap();
        assert_eq!((m.n_past(), rows(&m)), (317, 512));
        let mut full = make(600_000_000, group);
        block_on(prefill(&mut full, &prompt(509, 2), &TestHost, &|| false)).unwrap();
        assert_eq!(rows(&full), 512);
    }
}
