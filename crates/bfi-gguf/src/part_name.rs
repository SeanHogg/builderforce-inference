//! The names of a model's files. A large model comes in several, named as llama.cpp names
//! them (`SPLIT_PATH_FORMAT`, `%s-%05d-of-%05d.gguf`): `<name>-00001-of-00003.gguf` and so
//! on, side by side in one folder. The first is the one a model is opened by.
//!
//! [`model_files`] is the ONE answer to "which files is this model": a size, a stamp or a
//! removal that covers a model goes over it.

use std::path::{Path, PathBuf};

/// Digits of each number in a part's name.
const DIGITS: usize = 5;

/// The name of one part of a model in several files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartName {
    model: String,
    /// Counted from 1, as the name spells it.
    no: u16,
    count: u16,
    /// `gguf`, in the letter case of the name.
    extension: String,
}

impl PartName {
    /// `name`, a file's name or a `/`-separated path, read as a part's. `None` for any other
    /// name, and for the only file of a model (`-00001-of-00001`).
    pub fn parse(name: &str) -> Option<Self> {
        let (rest, extension) = name.rsplit_once('.')?;
        let (rest, count) = rest.rsplit_once("-of-")?;
        let (model, no) = rest.rsplit_once('-')?;
        let (no, count) = (number(no)?, number(count)?);
        let is_part = extension.eq_ignore_ascii_case("gguf")
            && count > 1
            && (1..=count).contains(&no)
            && !model.is_empty()
            && !model.ends_with('/');
        is_part.then(|| Self { model: model.to_string(), no, count, extension: extension.to_string() })
    }

    /// The file name of `path` read as a part's ([`Self::parse`]).
    pub fn of(path: &Path) -> Option<Self> {
        Self::parse(path.file_name()?.to_str()?)
    }

    /// The model's name: what every part's name starts with.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Which part it is, from 1.
    pub fn no(&self) -> u16 {
        self.no
    }

    /// How many parts the model has.
    pub fn count(&self) -> u16 {
        self.count
    }

    /// The name of part `no` (from 1) of the same model.
    pub fn with_no(&self, no: u16) -> String {
        let Self { model, count, extension, .. } = self;
        format!("{model}-{no:0width$}-of-{count:0width$}.{extension}", width = DIGITS)
    }

    /// The name of every part, the first one first.
    pub fn names(&self) -> Vec<String> {
        (1..=self.count).map(|no| self.with_no(no)).collect()
    }

    /// Every part in the folder of `path`, the first one first.
    pub fn files_beside(&self, path: &Path) -> Vec<PathBuf> {
        self.names().into_iter().map(|name| path.with_file_name(name)).collect()
    }
}

/// A number as a part's name writes it.
fn number(text: &str) -> Option<u16> {
    let is_number = text.len() == DIGITS && text.bytes().all(|b| b.is_ascii_digit());
    is_number.then(|| text.parse().ok()).flatten()
}

/// Every file of the model opened by the file at `path`, that one first: all its parts when
/// `path` is named as the first of several, else `path` alone. By the name only, no file is
/// looked at, so a part may turn out to be missing.
pub fn model_files(path: &Path) -> Vec<PathBuf> {
    match PartName::of(path) {
        Some(name) if name.no == 1 => name.files_beside(path),
        _ => vec![path.to_path_buf()],
    }
}

/// The name of the model that the file at `path` holds, or holds a part of: the file's stem,
/// without a part's numbers.
pub fn model_name(path: &Path) -> Option<String> {
    let stem = || Some(path.file_stem()?.to_str()?.to_string());
    PartName::of(path).map(|name| name.model).or_else(stem)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_parts_name_is_read_and_written_as_llama_cpp_does() {
        let name = PartName::parse("GLM-4.5-Q4_K_M-00002-of-00012.gguf").unwrap();
        assert_eq!((name.model(), name.no(), name.count()), ("GLM-4.5-Q4_K_M", 2, 12));
        assert_eq!(name.with_no(1), "GLM-4.5-Q4_K_M-00001-of-00012.gguf");
        assert_eq!(name.names().len(), 12);
        let in_a_repo = PartName::parse("Q4_K_M/m-00001-of-00002.gguf").unwrap();
        assert_eq!(in_a_repo.names(), ["Q4_K_M/m-00001-of-00002.gguf", "Q4_K_M/m-00002-of-00002.gguf"]);
        assert_eq!(PartName::parse("m-00001-of-00002.GGUF").unwrap().with_no(2), "m-00002-of-00002.GGUF");
    }

    #[test]
    fn any_other_name_is_not_a_parts() {
        let others = [
            "m.gguf",
            "m-1-of-2.gguf",
            "m-00001-of-00001.gguf",
            "m-00000-of-00002.gguf",
            "m-00003-of-00002.gguf",
            "m-00001-of-99999.gguf",
            "m-+0001-of-00002.gguf",
            "-00001-of-00002.gguf",
            "dir/-00001-of-00002.gguf",
            "m-00001-of-00002.gguf.partial",
            "m-00001-of-00002",
        ];
        for name in others {
            assert_eq!(PartName::parse(name), None, "{name}");
            assert_eq!(model_files(Path::new(name)), [Path::new(name)], "{name}");
        }
    }

    #[test]
    fn a_models_files_are_all_its_parts_and_are_found_by_the_first() {
        let first = Path::new("store").join("m-00001-of-00002.gguf");
        let second = Path::new("store").join("m-00002-of-00002.gguf");
        assert_eq!(model_files(&first), [first.clone(), second.clone()]);
        assert_eq!(model_files(&second), [second.clone()], "a model is not opened by a later part");
        for part in [&first, &second] {
            assert_eq!(model_name(part).as_deref(), Some("m"));
        }
        assert_eq!(model_name(Path::new("store/Q4_K.M.gguf")).as_deref(), Some("Q4_K.M"));
        assert_eq!(model_name(Path::new("m-00001-of-00001.gguf")).as_deref(), Some("m-00001-of-00001"));
        assert_eq!(model_name(Path::new("")), None);
    }
}
