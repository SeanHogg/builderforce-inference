//! What a user asks for the experts of a model: `BFI_EXPERT_MEMORY`, or a host's own option in
//! the same words.

use std::sync::OnceLock;

use anyhow::{anyhow, Error, Result};

use super::limits::Limits;

pub(super) const ENV: &str = "BFI_EXPERT_MEMORY";

/// How much memory the experts of a model may take.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpertMemory {
    /// All of them are in memory when the model fits, and else they are read from disk through
    /// what it leaves.
    #[default]
    Auto,
    /// All of them are in memory.
    All,
    /// They are read from disk through this many bytes.
    Bytes(u64),
}

impl ExpertMemory {
    /// `auto`, `all` or a size. An error names the setting as `name`.
    pub fn parse(name: &str, value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "all" => Ok(Self::All),
            size => {
                let bytes = parse_size(size).ok_or_else(|| anyhow!("{name}={value:?} is not auto, all or a size such as 24GiB"))?;
                Ok(Self::Bytes(bytes))
            }
        }
    }

    /// `BFI_EXPERT_MEMORY`, read once.
    pub fn from_env() -> Result<Self> {
        static ASKED: OnceLock<Result<ExpertMemory, String>> = OnceLock::new();
        let read = || match std::env::var_os(ENV) {
            None => Ok(Self::Auto),
            Some(value) => Self::parse(ENV, &value.to_string_lossy()).map_err(|e| e.to_string()),
        };
        ASKED.get_or_init(read).clone().map_err(Error::msg)
    }

    /// What experts that are read from disk leave free for as long as the model is loaded, when it
    /// was loaded by `limits`: the reserve of that load. `None` for a stated size, which stays
    /// what it is, and where the system does not say what is available.
    pub fn keep_free(self, limits: Limits) -> Option<u64> {
        match self {
            Self::Auto => limits.reserve(),
            Self::All | Self::Bytes(_) => None,
        }
    }
}

/// Whether `BFI_EXPERT_MEMORY` can be read, for a host to check when it starts.
pub fn check_expert_memory_env() -> Result<()> {
    ExpertMemory::from_env()?;
    Ok(())
}

/// `24GiB`, `1.5gb`, `512 mib` or a number of bytes, in lower case. `None` for anything else.
fn parse_size(size: &str) -> Option<u64> {
    let unit_at = size.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(size.len());
    let (number, unit) = size.split_at(unit_at);
    let unit: u64 = match unit.trim_start() {
        "" | "b" => 1,
        "kib" => 1 << 10,
        "mib" => 1 << 20,
        "gib" => 1 << 30,
        "tib" => 1 << 40,
        "kb" => 1_000,
        "mb" => 1_000_000,
        "gb" => 1_000_000_000,
        "tb" => 1_000_000_000_000,
        _ => return None,
    };
    let bytes = number.parse::<f64>().ok()? * unit as f64;
    (1.0..u64::MAX as f64).contains(&bytes).then_some(bytes as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn only_a_budget_that_auto_chose_leaves_the_reserve_of_its_load_free() {
        let with = |available| Limits { total: 64 * GIB, budget: 48 * GIB, available, exact: true };
        for (available, free) in [(Some(40 * GIB), Some(2 * GIB)), (Some(GIB), Some(GIB / 2)), (None, None)] {
            assert_eq!(ExpertMemory::Auto.keep_free(with(available)), free, "{available:?}");
        }
        assert_eq!([ExpertMemory::All, ExpertMemory::Bytes(GIB)].map(|asked| asked.keep_free(with(Some(40 * GIB)))), [None; 2]);
    }

    #[test]
    fn the_setting_is_auto_all_or_a_size() {
        let read = |value| ExpertMemory::parse(ENV, value).ok();
        assert_eq!([read(""), read(" Auto "), read("ALL")], [Some(ExpertMemory::Auto), Some(ExpertMemory::Auto), Some(ExpertMemory::All)]);
        for (value, bytes) in [
            ("24GiB", 24 * GIB),
            ("1.5 gib", 3 * GIB / 2),
            ("512MiB", GIB / 2),
            ("8KiB", 8192),
            ("2TiB", 2048 * GIB),
            ("24GB", 24_000_000_000),
            ("3mb", 3_000_000),
            ("4096", 4096),
            ("4096b", 4096),
        ] {
            assert_eq!(read(value), Some(ExpertMemory::Bytes(bytes)), "{value}");
        }
        for value in ["0", "GiB", "-1GiB", "24G", "1e9", "1.2.3MiB", "inf", "24GiB please", "99999999999TiB", "some"] {
            let refused = ExpertMemory::parse(ENV, value).unwrap_err().to_string();
            assert_eq!(refused, format!("BFI_EXPERT_MEMORY={value:?} is not auto, all or a size such as 24GiB"));
        }
    }
}
