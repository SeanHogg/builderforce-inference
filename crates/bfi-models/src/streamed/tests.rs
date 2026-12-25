//! The family table against the two things that read it: the loaders' check and `support()`.

use std::collections::BTreeMap;

use bfi_gguf::writer::write_gguf;
use bfi_gguf::MetaValue;

use super::*;
use crate::arch::{architecture_for, ArchReg};

const BACKENDS: [StreamBackend; 2] = [StreamBackend::Cpu, StreamBackend::WebGpu];

/// A header that names `arch` and nothing else.
fn header(arch: &str) -> ModelHeader {
    let meta = BTreeMap::from([("general.architecture".to_string(), MetaValue::String(arch.into()))]);
    ModelHeader::from_bytes(&write_gguf(&meta, &[]).unwrap()).unwrap()
}

#[test]
fn regression_each_backend_accepts_exactly_the_families_it_lists() {
    // regression: one list stood for both backends, so a family could not run on one alone.
    for backend in BACKENDS {
        let listed = streamed_architectures(backend);
        for reg in inventory::iter::<ArchReg>() {
            let arch = reg.0.name();
            let got = accepted(&header(arch), backend, "test engine");
            assert_eq!(got.is_ok(), listed.contains(&arch), "{arch} on {backend:?}");
            if let Err(e) = got {
                let only = listed.join(", ");
                assert_eq!(e.to_string(), format!("architecture '{arch}' is not supported by the test engine ({only} only)"));
            }
        }
    }
}

#[test]
fn every_row_is_one_family_the_file_loader_also_knows() {
    for (i, family) in FAMILIES.iter().enumerate() {
        assert!(architecture_for(family.name).is_some(), "{} has a file loader", family.name);
        assert!(!family.backends.is_empty(), "{} runs somewhere", family.name);
        assert!(FAMILIES[..i].iter().all(|f| f.name != family.name), "{} has one row", family.name);
        let error = family.open(&header(family.name)).err().expect("a header without sizes").to_string();
        assert!(error.contains(&format!("{}.", family.name)), "the row opens its own family: {error}");
    }
}

#[test]
fn a_header_without_an_architecture_is_refused() {
    let nameless = ModelHeader::from_bytes(&write_gguf(&BTreeMap::new(), &[]).unwrap()).unwrap();
    let error = accepted(&nameless, StreamBackend::Cpu, "CPU engine").err().expect("refused").to_string();
    assert_eq!(error, "GGUF missing metadata key general.architecture");
}
