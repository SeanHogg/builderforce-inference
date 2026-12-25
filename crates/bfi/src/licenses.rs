//! `bfi --licenses`: the licence texts a bare download must carry, in the binary itself.

use std::io::{ErrorKind, Write};

use anyhow::Result;

/// bfi's licence, then the notices of the projects and crates in it.
const TEXTS: [&str; 2] = [include_str!("../../../LICENSE"), include_str!("../../../THIRD_PARTY_NOTICES")];

/// Write [`TEXTS`] to `out`. A reader that has read enough (`bfi --licenses | head`) is no
/// error.
pub fn print_licenses(out: &mut impl Write) -> Result<()> {
    match write_all(out) {
        Err(e) if e.kind() == ErrorKind::BrokenPipe => Ok(()),
        written => Ok(written?),
    }
}

fn write_all(out: &mut impl Write) -> std::io::Result<()> {
    for text in TEXTS {
        writeln!(out, "{text}")?;
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_licence_and_every_notice_are_printed() {
        let mut out = Vec::new();
        print_licenses(&mut out).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(TEXTS.iter().all(|text| out.contains(text)), "both files, whole");
        let copyright = TEXTS[0].lines().find(|l| l.starts_with("Copyright (c)")).expect("LICENSE has its copyright line");
        for part in [copyright, "The ggml authors", "Mozilla Public License"] {
            assert!(out.contains(part), "{part}");
        }
    }

    /// Fails every write with one kind of error.
    struct Fails(ErrorKind);

    impl Write for Fails {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(self.0.into())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_reader_that_stops_is_no_error_and_any_other_failure_is() {
        assert!(print_licenses(&mut Fails(ErrorKind::BrokenPipe)).is_ok());
        let err = print_licenses(&mut Fails(ErrorKind::StorageFull)).unwrap_err();
        assert_eq!(err.downcast_ref::<std::io::Error>().unwrap().kind(), ErrorKind::StorageFull);
    }
}
