//! What a measurement holds for: this GPU and driver, this shape of model, this bfi, this CPU.

use std::collections::BTreeSet;

use serde::Serialize;
use sha2::{Digest, Sha256};

/// The GPU, as bfi-core's `AdapterIdentity` names it. That type exists only in a GPU build.
#[derive(Clone, Debug, Serialize)]
pub struct AdapterParts<'a> {
    pub name: &'a str,
    /// Discrete, integrated and so on, in any fixed spelling.
    pub kind: &'a str,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver: &'a str,
    pub driver_version: &'a str,
    pub backend: &'a str,
}

/// What decides a model's speed. Two files of one shape share an entry.
#[derive(Clone, Debug, Serialize)]
pub struct ModelParts<'a> {
    pub architecture: &'a str,
    pub layers: usize,
    /// Embedding, feed-forward, heads and the like, always in the same order.
    pub widths: &'a [usize],
    pub weight_formats: BTreeSet<&'a str>,
}

#[derive(Clone, Debug, Serialize)]
pub struct KeyParts<'a> {
    pub adapter: AdapterParts<'a>,
    pub model: ModelParts<'a>,
    pub kv_type: &'a str,
    pub bfi_version: &'a str,
    pub cpu_name: &'a str,
    pub threads: usize,
}

/// The parts as one name: the cache's key, and part of the marker's file name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceKey(String);

impl DeviceKey {
    pub fn new(parts: &KeyParts) -> Self {
        // JSON delimits every part, so text cannot move from one into the next.
        let json = serde_json::to_vec(parts).expect("strings and integers serialize");
        Self(hex::encode(Sha256::digest(json)))
    }

    /// Asking the driver for an adapter at all. A model's key names the adapter, so that has to
    /// happen before there is one.
    pub fn adapter() -> Self {
        Self("adapter".into())
    }

    pub(super) fn is_adapter(&self) -> bool {
        *self == Self::adapter()
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Whether `text` is what [`Self::new`] makes.
    pub(super) fn is_digest(text: &str) -> bool {
        text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device_choice::fakes::key_parts;

    #[test]
    fn a_change_of_any_part_changes_the_key() {
        let changes: [fn(&mut KeyParts<'static>); 15] = [
            |_| {},
            |p| p.adapter.name = "other",
            |p| p.adapter.kind = "other",
            |p| p.adapter.vendor_id += 1,
            |p| p.adapter.device_id += 1,
            |p| p.adapter.driver = "other",
            |p| p.adapter.driver_version = "other",
            |p| p.adapter.backend = "other",
            |p| p.model.architecture = "other",
            |p| p.model.layers += 1,
            |p| p.model.widths = &[2560, 9729, 32, 8],
            |p| p.model.weight_formats = BTreeSet::from(["Q8_0"]),
            |p| p.kv_type = "other",
            |p| p.bfi_version = "other",
            |p| p.cpu_name = "other",
        ];
        let mut keys: Vec<String> = changes
            .iter()
            .map(|change| {
                let mut parts = key_parts("qwen3");
                change(&mut parts);
                DeviceKey::new(&parts).as_str().to_string()
            })
            .collect();
        let mut threads = key_parts("qwen3");
        threads.threads += 1;
        keys.push(DeviceKey::new(&threads).as_str().to_string());
        assert_eq!(keys.iter().collect::<BTreeSet<_>>().len(), keys.len());
    }

    #[test]
    fn equal_parts_give_one_key_that_is_a_file_name() {
        let mut parts = key_parts("qwen3");
        let key = DeviceKey::new(&parts);
        parts.model.weight_formats = BTreeSet::from(["F16", "Q8_0", "F16"]);
        assert_eq!(DeviceKey::new(&parts), key, "the formats' order and repeats do not count");
        assert!(DeviceKey::is_digest(key.as_str()) && !key.is_adapter());
        assert!(!DeviceKey::is_digest(DeviceKey::adapter().as_str()));
    }

    #[test]
    fn text_does_not_move_between_parts() {
        let (mut a, mut b) = (key_parts("qwen3"), key_parts("qwen3"));
        (a.adapter.driver, a.adapter.driver_version) = ("mesa 2", "5");
        (b.adapter.driver, b.adapter.driver_version) = ("mesa ", "25");
        assert_ne!(DeviceKey::new(&a), DeviceKey::new(&b));
    }
}
