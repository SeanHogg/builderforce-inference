//! Finding a header's tensors by name without a scan: a load asks for each of them about
//! three times, which scans make quadratic (supported models have 200 to 1,000).

use std::collections::HashMap;

use crate::header::{ModelHeader, TensorInfo};

/// Where each tensor of a header is, by name. `ModelHeader::tensors` is public, so only a
/// header nobody can change any more is indexed ([`ModelHeader::sealed`]): one a
/// [`crate::GgufFile`] or a [`crate::TensorStream`] holds and lends out. Any other header has
/// none ([`Default`]) and is scanned, and so is a copy of an indexed one, which its owner
/// may change: an answer is never stale.
#[derive(Default)]
pub struct TensorIndex(Option<HashMap<String, usize>>);

impl Clone for TensorIndex {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for TensorIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TensorIndex({:?})", self.0.as_ref().map(HashMap::len))
    }
}

impl ModelHeader {
    /// This header, indexed: for an owner that never lends it out to be changed.
    pub(crate) fn sealed(mut self) -> Self {
        let mut by_name = HashMap::with_capacity(self.tensors.len());
        for (place, tensor) in self.tensors.iter().enumerate() {
            by_name.entry(tensor.name.clone()).or_insert(place);
        }
        self.index = TensorIndex(Some(by_name));
        self
    }

    /// The first tensor named `name`: by the index when there is one, else by a scan.
    pub(crate) fn find_tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.find_place(name).map(|place| &self.tensors[place])
    }

    /// Where [`Self::find_tensor`]'s answer is in `tensors`.
    pub(crate) fn find_place(&self, name: &str) -> Option<usize> {
        if let Some(by_name) = &self.index.0 {
            return by_name.get(name).copied();
        }
        let looked_at = |_: &&TensorInfo| {
            #[cfg(test)]
            tests::SCANNED.set(tests::SCANNED.get() + 1);
        };
        self.tensors.iter().inspect(looked_at).position(|t| t.name == name)
    }
}

#[cfg(test)]
mod tests {
    use crate::hostile_tests::{file, floats};
    use crate::{GgufFile, TensorStream};

    thread_local! {
        /// Names a scan looked at on this thread.
        pub(super) static SCANNED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    fn scanned(f: impl FnOnce()) -> usize {
        let before = SCANNED.get();
        f();
        SCANNED.get() - before
    }

    #[test]
    fn regression_a_load_finds_every_tensor_without_scanning_the_names() {
        // regression: a loader asks the header, then the file for the tensor and its bytes:
        // 3 scans a tensor, 13.5 million names for a file of 3,000.
        for n in [100, 1_000, 10_000] {
            let (names, bytes) = floats(n);
            let file = GgufFile::from_bytes("m", bytes.clone()).unwrap();
            let load = scanned(|| {
                for (i, name) in names.iter().enumerate() {
                    assert_eq!(file.header().tensor(name).unwrap().offset, 4 * i as u64);
                    assert_eq!(file.tensor_info(name).unwrap().offset, 4 * i as u64);
                    assert_eq!(file.tensor_bytes(name).unwrap().len(), 4);
                    assert!(file.header().tensor(&format!("{name}.optional")).is_err(), "a probe that misses");
                }
            });
            assert_eq!(load, 0, "{n} tensors of a file");

            let mut stream = TensorStream::new();
            stream.push(&bytes).unwrap();
            let header = stream.header().unwrap();
            let streamed = scanned(|| names.iter().for_each(|name| assert!(header.tensor(name).is_ok())));
            assert_eq!(streamed, 0, "{n} tensors of a stream");
            // What each of those lookups cost before: the header's own scan.
            let owned = header.clone();
            assert_eq!(scanned(|| assert!(owned.tensor(&names[n - 1]).is_ok())), n);
        }
    }

    #[test]
    fn a_changed_header_never_answers_for_what_it_was() {
        let (names, bytes) = floats(3);
        let file = GgufFile::from_bytes("m", bytes).unwrap();
        let mut header = file.header().clone();
        // Renamed in place: neither the length nor the buffer changed.
        header.tensors[0].name = "renamed".into();
        assert!(header.tensor(&names[0]).is_err());
        assert_eq!(header.tensor("renamed").unwrap().offset, 0);
        header.tensors.swap(1, 2);
        assert_eq!(header.tensor(&names[2]).unwrap().offset, 8);
        // An earlier tensor takes a later one's name: the first still wins.
        header.tensors[0].name = names[1].clone();
        assert_eq!(header.tensor(&names[1]).unwrap().offset, 0);
        header.tensors.clear();
        assert!(header.tensor(&names[1]).is_err());
        assert!(file.header().tensor(&names[0]).is_ok(), "the file's own is untouched");
    }

    #[test]
    fn a_name_listed_twice_is_its_first_tensor_indexed_or_scanned() {
        let twice = GgufFile::from_bytes("m", file(&[("w", &[1], 0), ("w", &[1], 4)], 8)).unwrap();
        assert_eq!(twice.header().tensor("w").unwrap().offset, 0);
        assert_eq!(twice.header().clone().tensor("w").unwrap().offset, 0);
    }
}
