//! Answering `support()`.
//!
//! The first probe may wait seconds for a driver. libuv has four threads for a whole
//! process, which Node also needs for files and DNS, and every worker of the process may
//! ask at the same moment. So the probe runs on a thread of its own, one at a time, and
//! answers everyone who asked meanwhile, whichever worker they are in.

use std::panic::catch_unwind;
use std::sync::{Mutex, MutexGuard, PoisonError};

use bfi_core::panic_message;
use bfi_engine::{error, Kind};

use crate::support;
use crate::thread::{emit, Events};

/// Who waits for the probe that is running; empty when none is.
static WAITING: Mutex<Vec<Events>> = Mutex::new(Vec::new());

fn waiting() -> MutexGuard<'static, Vec<Events>> {
    WAITING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Answer `asker` with the running probe's record, or start one. It gets `done` with the
/// record's JSON, or `error`.
pub fn ask(asker: Events) {
    let first = {
        let mut waiting = waiting();
        waiting.push(asker);
        waiting.len() == 1
    };
    if !first {
        return;
    }
    if let Err(e) = std::thread::Builder::new().name("bfi-probe".into()).spawn(|| answer(probe())) {
        answer(Err(format!("could not start the probe: {e}")));
    }
}

fn probe() -> Result<String, String> {
    catch_unwind(|| {
        #[cfg(feature = "test-hooks")]
        crate::hooks::probing();
        support::probe().to_json().to_string()
    })
    .map_err(|panic| format!("the probe panicked: {}", panic_message(&*panic)))
}

fn answer(record: Result<String, String>) {
    let (kind, payload) = match record {
        Ok(json) => ("done", json),
        Err(why) => ("error", error(Kind::Engine, why).to_string()),
    };
    // Unlocked while answering; who asks from now on gets a new probe.
    let askers = std::mem::take(&mut *waiting());
    askers.iter().for_each(|asker| emit(asker, kind, payload.clone()));
}
