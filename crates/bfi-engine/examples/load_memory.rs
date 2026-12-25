//! Measurement only (Linux): the process's memory over one CPU load, the file read in 1 MiB
//! chunks: before it, the peak during it, and after it.
use std::future::Future;
use std::io::Read;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

use bfi_engine::{ByteSource, Device, EngineError, EngineState, HostProfile, LoadOptions};

struct File(std::fs::File);

impl ByteSource for File {
    async fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        let mut chunk = Vec::with_capacity(1 << 20);
        (&mut self.0).take(1 << 20).read_to_end(&mut chunk).unwrap();
        Ok((!chunk.is_empty()).then_some(chunk))
    }
}

fn kib(key: &str) -> u64 {
    let text = std::fs::read_to_string("/proc/self/status").unwrap();
    text.lines().find(|l| l.starts_with(key)).unwrap().split_whitespace().nth(1).unwrap().parse().unwrap()
}

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let bytes = std::fs::metadata(&path).unwrap().len();
    let mut source = File(std::fs::File::open(&path).unwrap());
    let before = kib("VmHWM");
    let profile = HostProfile::native(12 << 30);
    let started = std::time::Instant::now();
    let mut progress = |_, _| {};
    let load = pin!(EngineState::load(&Device::Cpu, &profile, &mut source, bytes as f64, &mut progress, LoadOptions::default()));
    let Poll::Ready(loaded) = load.poll(&mut Context::from_waker(Waker::noop())) else {
        panic!("the load waits for something");
    };
    if let Err(e) = &loaded {
        panic!("{e}");
    }
    println!(
        "LOAD file {} KiB | before {before} | peak {} | after {} KiB | {:.2} s",
        bytes / 1024, kib("VmHWM"), kib("VmRSS"), started.elapsed().as_secs_f64(),
    );
}
