//! The family table against the two things that read it: the loaders' check and `support()`.

use std::collections::BTreeMap;

use bfi_gguf::writer::write_gguf;
use bfi_gguf::MetaValue;

use super::*;
use crate::arch::{architecture_for, ArchReg};
use crate::test_fixtures::{streamed_whole, typed_toy};
use crate::StreamLoader;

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

/// The CPU loader's logits for a toy whose every matrix has type `ty`.
fn cpu_logits(ty: &'static bfi_gguf::GgmlType) -> anyhow::Result<Vec<f32>> {
    let (stream, tensors) = streamed_whole(&typed_toy(ty));
    let mut loader = StreamLoader::new(Arc::new(bfi_core::CpuBackend), stream.header().unwrap())?;
    for t in tensors {
        loader.accept(t)?;
    }
    Ok(loader.finish(8, DType::F32)?.forward(&[1, 5, 3])?.as_slice().to_vec())
}

#[test]
fn regression_the_cpu_loads_and_runs_exactly_the_types_it_lists() {
    // regression: a host had to keep its own list of the types each backend takes.
    let listed = streamed_weight_types(StreamBackend::Cpu);
    assert!(listed.contains(&"Q4_K"), "{listed:?}");
    for ty in TYPES {
        let ran = cpu_logits(ty);
        assert_eq!(ran.is_ok(), listed.contains(&ty.name), "{}: {:?}", ty.name, ran.as_ref().err());
        if let Ok(logits) = ran {
            assert!(logits.len() == 8 && logits.iter().all(|v| v.is_finite()), "{}: {logits:?}", ty.name);
        }
    }
}
