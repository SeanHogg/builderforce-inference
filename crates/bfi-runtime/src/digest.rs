//! Artifact file digests: the ONE Rust definition of every `ArtifactFile.digestAlg`, the
//! same as `@builderforce/model-artifact` `digest.ts` (own-model spec §2), and the
//! verification of a stored tenant artifact against its manifest.
//!
//! - `sha256`: sha256 of the file's bytes.
//! - `sha256-parts-32MiB`: sha256 over the concatenation of the ordered RAW 32-byte sha256
//!   digests of the file's fixed [`DIGEST_PART_BYTES`] parts (the last part may be short).
//!   An empty file is one empty part, so its digest is `sha256(sha256(""))`; a file of at
//!   most one part is `sha256(sha256(file))`.
//!
//! Hashing streams: a multi-GB file is never read into memory. Verification is explicit
//! (`bfi verify`); a store scan, `bfi serve` and `bfi run` never hash.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::manifest::{ArtifactDir, ArtifactFile, ArtifactManifest};

/// The fixed part size `sha256-parts-32MiB` is defined over (`ARTIFACT_DIGEST_PART_BYTES`).
pub const DIGEST_PART_BYTES: u64 = 32 * 1024 * 1024;

/// How much of a file one read takes while hashing.
const READ_BYTES: usize = 1 << 20;

/// `ArtifactDigestAlg`: how a manifest file entry's `sha256` was computed.
///
/// Forward-compatible: a value bfi does not know is kept as [`DigestAlg::Unknown`] (and
/// written back as it was), so a manifest from a newer platform still lists and serves;
/// only `bfi verify` fails that file ("unsupported digestAlg <x>").
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum DigestAlg {
    /// Absent `digestAlg` reads as this (every manifest written before the field existed).
    #[default]
    Sha256,
    Sha256Parts32MiB,
    /// A value this bfi cannot compute, as the manifest spells it.
    Unknown(String),
}

impl DigestAlg {
    /// The id as the contract spells it (an unknown one as the manifest spelled it).
    pub fn id(&self) -> &str {
        match self {
            Self::Sha256 => "sha256",
            Self::Sha256Parts32MiB => "sha256-parts-32MiB",
            Self::Unknown(id) => id,
        }
    }

    /// The algorithm a manifest's `digestAlg` value names.
    pub fn from_id(id: &str) -> Self {
        match id {
            "sha256" => Self::Sha256,
            "sha256-parts-32MiB" => Self::Sha256Parts32MiB,
            other => Self::Unknown(other.to_string()),
        }
    }

    /// Why this algorithm cannot be computed, when it cannot.
    fn unsupported(&self) -> Option<String> {
        matches!(self, Self::Unknown(_)).then(|| format!("unsupported digestAlg {}", self.id()))
    }
}

impl Serialize for DigestAlg {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.id())
    }
}

impl<'de> Deserialize<'de> for DigestAlg {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(Self::from_id(&String::deserialize(d)?))
    }
}

/// A streaming digest under one [`DigestAlg`]: [`update`](Self::update) with the bytes in
/// any chunking, then [`finish`](Self::finish) for the lowercase hex digest. A clone is
/// finished to know the digest so far.
#[derive(Clone)]
pub struct Digester {
    /// `sha256-parts-32MiB` (else plain `sha256`).
    in_parts: bool,
    part_bytes: u64,
    /// The whole file's hash (`sha256`), or the current part's (`sha256-parts-32MiB`).
    current: Sha256,
    /// Bytes in the current part.
    part_len: u64,
    /// Closed parts so far.
    parts: u64,
    /// The hash over the closed parts' raw digests.
    over_parts: Sha256,
}

impl Digester {
    /// A digester under `alg`; an [`DigestAlg::Unknown`] one cannot be computed (`InvalidInput`).
    pub fn new(alg: &DigestAlg) -> io::Result<Self> {
        if let Some(why) = alg.unsupported() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, why));
        }
        Ok(Self::with_part_bytes(*alg == DigestAlg::Sha256Parts32MiB, DIGEST_PART_BYTES))
    }

    /// A digester whose parts are `part_bytes` long: [`DIGEST_PART_BYTES`] for the contract,
    /// a small size where a test needs several parts.
    fn with_part_bytes(in_parts: bool, part_bytes: u64) -> Self {
        assert!(part_bytes > 0, "a part holds at least one byte");
        Self { in_parts, part_bytes, current: Sha256::new(), part_len: 0, parts: 0, over_parts: Sha256::new() }
    }

    pub fn update(&mut self, mut bytes: &[u8]) {
        if !self.in_parts {
            self.current.update(bytes);
            return;
        }
        while !bytes.is_empty() {
            let room = usize::try_from(self.part_bytes - self.part_len).unwrap_or(usize::MAX);
            let (head, rest) = bytes.split_at(room.min(bytes.len()));
            self.current.update(head);
            self.part_len += head.len() as u64;
            bytes = rest;
            if self.part_len == self.part_bytes {
                self.close_part();
            }
        }
    }

    /// [`update`](Self::update) with everything `reader` yields, streamed: how many bytes.
    pub fn update_from(&mut self, mut reader: impl Read) -> io::Result<u64> {
        let mut buf = vec![0u8; READ_BYTES];
        let mut total = 0u64;
        loop {
            let n = match reader.read(&mut buf) {
                Ok(0) => return Ok(total),
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            self.update(&buf[..n]);
            total += n as u64;
        }
    }

    fn close_part(&mut self) {
        let part = std::mem::take(&mut self.current).finalize();
        self.over_parts.update(part);
        self.part_len = 0;
        self.parts += 1;
    }

    /// The lowercase hex digest. Under `sha256-parts-32MiB` a short last part is closed,
    /// and an empty input is one empty part (as `digest.ts` loops at least once).
    pub fn finish(mut self) -> String {
        if !self.in_parts {
            return hex::encode(self.current.finalize());
        }
        if self.part_len > 0 || self.parts == 0 {
            self.close_part();
        }
        hex::encode(self.over_parts.finalize())
    }
}

/// The digest of everything `reader` yields under `alg`, and how many bytes that was. An
/// unknown `alg` is an `InvalidInput` error before anything is read.
pub fn digest_reader(reader: impl Read, alg: &DigestAlg) -> io::Result<(String, u64)> {
    let mut digester = Digester::new(alg)?;
    let total = digester.update_from(reader)?;
    Ok((digester.finish(), total))
}

/// The digest of the file at `path` under `alg`, streamed.
pub fn digest_file(path: &Path, alg: &DigestAlg) -> io::Result<String> {
    Ok(digest_reader(File::open(path)?, alg)?.0)
}

/// Whether the file at `path` is the manifest entry `file`: an algorithm this bfi can
/// compute, then its size (no hash is spent on a wrong size), then its digest under its
/// algorithm against `file.sha256` (compared lowercase). `Err` is why not.
pub fn verify_file(path: &Path, file: &ArtifactFile) -> Result<(), String> {
    let name = &file.path;
    let alg = file.alg();
    if let Some(why) = alg.unsupported() {
        return Err(format!("{name}: {why}"));
    }
    file.size_on_disk(path)?;
    let got = digest_file(path, &alg).map_err(|e| format!("{name}: {e}"))?;
    let want = file.sha256.to_ascii_lowercase();
    if got != want {
        return Err(format!("{name}: {} {got} does not match the manifest's {want}", alg.id()));
    }
    Ok(())
}

/// Every file the manifest `m` lists, verified inside the artifact directory `dir` (a path
/// outside it, by its path or through a symlink, is refused, never read
/// ([`ArtifactFile::path_in`]): one result per file, in manifest order.
pub fn verify_artifact(dir: &Path, m: &ArtifactManifest) -> Vec<(String, Result<(), String>)> {
    let artifact = ArtifactDir::open(dir);
    m.files
        .iter()
        .map(|file| {
            let path = artifact.as_ref().map_err(Clone::clone).and_then(|a| a.path_of(file));
            let result = path.and_then(|path| verify_file(&path, file));
            (file.path.clone(), result)
        })
        .collect()
}

#[cfg(test)]
mod tests;
