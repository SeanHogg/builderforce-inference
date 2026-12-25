//! Where a request's draws come from: its generator, and the seed that starts it.

use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Deserialize;
use serde_json::Value;

/// SplitMix64 from any seed: the state only counts, and every output is mixed, so seeds as
/// close as 0, 1 and 2 share no draws. No extra rand crate.
#[derive(Debug, Clone)]
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    pub(crate) fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)
    }
}

/// What the host gave [`add_entropy`].
static ENTROPY: AtomicU64 = AtomicU64::new(0);

/// Mix a host's random bits into every later [`fresh_seed`]. A browser must: its standard
/// library has no random source, so the hasher keys repeat after a page load.
pub fn add_entropy(bits: u64) {
    ENTROPY.fetch_xor(bits, Ordering::Relaxed);
}

/// A seed for a request that gives none: another one at every call. It comes from the
/// standard library's random hasher keys, which the operating system seeds, and from
/// [`add_entropy`].
pub fn fresh_seed() -> u64 {
    mixed_seed(std::collections::hash_map::RandomState::new().hash_one(()), ENTROPY.load(Ordering::Relaxed))
}

pub(super) fn mixed_seed(hashed: u64, entropy: u64) -> u64 {
    Rng(hashed ^ entropy).next_u64()
}

/// A request's `seed` as every API takes it: an integer of 64 bits, signed or not, or a
/// float that is one (`1.0`). It is judged by [`Self::integer`] and not while the body is
/// parsed, so that the client is told what is wrong with it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(transparent)]
pub struct RequestSeed(Value);

impl RequestSeed {
    pub fn integer(&self) -> Result<i128, String> {
        let float = |f: f64| (f.fract() == 0.0 && f.abs() < 2f64.powi(64)).then_some(f as i128);
        let whole = match &self.0 {
            Value::Number(n) => n.as_i64().map(i128::from).or(n.as_u64().map(i128::from)).or(n.as_f64().and_then(float)),
            _ => None,
        };
        whole
            .filter(|n| (i128::from(i64::MIN)..=i128::from(u64::MAX)).contains(n))
            .ok_or_else(|| format!("seed must be an integer from {} to {}", i64::MIN, u64::MAX))
    }

    /// The seed to sample from: this one, or a [`fresh_seed`] where a request gives none.
    pub fn or_fresh(seed: Option<&Self>) -> Result<u64, String> {
        seed.map_or_else(|| Ok(fresh_seed()), |seed| Ok(seed.integer()? as u64))
    }
}
