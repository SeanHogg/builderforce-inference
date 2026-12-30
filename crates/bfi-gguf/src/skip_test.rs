//! How every crate's tests skip themselves. It is in this crate because the others are built on it.

/// A test that skips itself says so on stdout: `SKIPPED <test>: <why>`, which
/// scripts/cargo-test-at-least.sh counts. The harness still calls it passed.
pub fn skip_test(why: &str) {
    println!("SKIPPED {}: {why}", std::thread::current().name().unwrap_or("a test"));
}
