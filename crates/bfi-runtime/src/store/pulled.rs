//! Models by a name that is not their own: the one they were pulled by, `org/name[:quant]` as
//! `bfi pull` and `POST /api/pull` take it, or a file's path in the store. The one rule for
//! which file a quant picks, in the Hub's listing and in the store alike.

use std::cmp::Reverse;
use std::ffi::OsStr;
use std::path::Path;

use bfi_gguf::PartName;

use super::{aliases_for_resolve, store_path, InstalledModel};
use crate::manifest::{tally, tenant_artifact_id};

/// How a quant stands in a path as a word of its own, the better the greater.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Fit {
    /// The start of a longer one: `Q4` in `Q4_K_M`.
    Start,
    Exact,
}

/// How `quant` stands in `path`, in any letter case. `None` when it is not there, or only
/// inside another word: `BF16` is not `F16`. No quant fits everything, and a vision projector
/// (`mmproj-F16.gguf`), which is no model, none.
fn fit(path: &str, quant: &str) -> Option<Fit> {
    let (path, quant) = (path.to_ascii_lowercase(), quant.to_ascii_lowercase());
    if path.contains("mmproj") {
        return None;
    }
    if quant.is_empty() {
        return Some(Fit::Exact);
    }
    let of_word = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
    let fit_at = |(at, found): (usize, &str)| {
        let after = path[at + found.len()..].chars().next();
        if of_word(path[..at].chars().next_back()) || of_word(after) {
            return None;
        }
        Some(if after == Some('_') { Fit::Start } else { Fit::Exact })
    };
    path.match_indices(quant.as_str()).filter_map(fit_at).max()
}

/// Whether `path` names `quant` as a word of its own: then a model pulled to it is found by
/// that quant.
pub fn names_quant(path: &str, quant: &str) -> bool {
    fit(path, quant).is_some()
}

/// Pick a GGUF in the repo that names `quant` as a word, in any letter case; the first part of
/// one in several. One with exactly the quant comes before one that only starts with it (`Q4`
/// before `Q4_0`), then the shortest. `None` when no file names it: never another quant's.
pub fn match_quant_file<'a>(paths: &'a [String], quant: Option<&str>) -> Option<&'a str> {
    let quant = quant.unwrap_or_default();
    let is_first_gguf = |path: &&str| {
        path.to_ascii_lowercase().ends_with(".gguf") && PartName::parse(path).is_none_or(|name| name.no() == 1)
    };
    let models = paths.iter().map(String::as_str).filter(is_first_gguf);
    let fitting = models.filter_map(|path| Some((path, fit(path, quant)?)));
    fitting.min_by_key(|(path, fit)| (Reverse(*fit), path.len())).map(|(path, _)| path)
}

/// `org/name[:quant]` in its two parts; `None` for any other name.
fn repo_and_quant(name: &str) -> Option<(&str, &str)> {
    let (repo, quant) = name.split_once(':').unwrap_or((name, ""));
    let (org, model) = repo.split_once('/')?;
    let is_repo = !org.is_empty() && !model.is_empty() && !model.contains('/');
    (is_repo && tenant_artifact_id(name).is_none()).then_some((repo, quant))
}

/// The path of `file` below `<folder>/resolve/main/`, where a pull puts what the repo has.
fn below_main(file: &Path, folder: &str) -> Option<String> {
    let is_named = |dir: Option<&Path>, name: &str| {
        dir.and_then(Path::file_name).and_then(OsStr::to_str).is_some_and(|there| there.eq_ignore_ascii_case(name))
    };
    let main = file.ancestors().skip(1).find(|dir| {
        let resolve = dir.parent();
        is_named(Some(*dir), "main") && is_named(resolve, "resolve") && is_named(resolve.and_then(Path::parent), folder)
    })?;
    Some(file.strip_prefix(main).ok()?.to_string_lossy().into_owned())
}

/// Those of `models` that `name` (`org/name[:quant]`) was pulled as, with the length of their
/// path in the repo. Where some have exactly the quant asked for, those alone.
fn pulled_as<'a, T>(models: &'a [T], file_of: impl Fn(&T) -> Option<&Path>, name: &str) -> Vec<(&'a T, usize)> {
    let Some((repo, quant)) = repo_and_quant(name) else { return Vec::new() };
    let folder = repo.replace('/', "--");
    let fitting = models.iter().inspect(|_| tally::model_name()).filter_map(|model| {
        let path = below_main(file_of(model)?, &folder)?;
        Some((model, fit(&path, quant)?, path.len()))
    });
    let fitting: Vec<_> = fitting.collect();
    let best = fitting.iter().map(|(_, fit, _)| *fit).max();
    fitting.into_iter().filter(|(_, fit, _)| Some(*fit) == best).map(|(model, _, len)| (model, len)).collect()
}

/// The one of `models` whose file is at `wanted`: the file itself, never what a link there leads
/// to, which may be another model's too.
fn at_path<'a, T>(models: &'a [T], file_of: impl Fn(&T) -> Option<&Path>, wanted: &Path) -> Option<&'a T> {
    let (name, folder) = (wanted.file_name()?, bf_home::canonicalize(wanted.parent()?).ok()?);
    let is_there = |file: &Path| {
        file.file_name() == Some(name) && file.parent().is_some_and(|there| bf_home::canonicalize(there).is_ok_and(|there| there == folder))
    };
    models.iter().find(|model| file_of(model).is_some_and(is_there))
}

/// All of `models` that `target`, a name or what it is an alias of, may lead to beside those
/// listed by it: the one whose file is at that path in `store`, else every one that was pulled
/// as it. For a removal, which must not choose between several: [`named_model`] is the one that
/// runs. `file_of` is a model's first file, `None` for a tenant's: that answers to its own name
/// alone.
pub fn models_led_to<'a, T>(models: &'a [T], file_of: impl Fn(&T) -> Option<&Path>, store: &Path, target: &str) -> Vec<&'a T> {
    match at_path(models, &file_of, &store.join(target)) {
        Some(model) => vec![model],
        None => pulled_as(models, file_of, target).into_iter().map(|(model, _)| model).collect(),
    }
}

/// The file of `model`, unless it is a tenant's.
fn plain_file(model: &InstalledModel) -> Option<&Path> {
    (model.provenance.is_none() && model.adapter.is_none()).then_some(model.path.as_path())
}

/// The model of `models` that `name` (`org/name[:quant]`) was pulled as; of several that fit
/// as well, the one with the shortest path, as a pull picks. Never a tenant model.
fn pulled_model<'a>(models: &'a [InstalledModel], name: &str) -> Option<&'a InstalledModel> {
    pulled_as(models, plain_file, name).into_iter().min_by_key(|(_, len)| *len).map(|(model, _)| model)
}

/// The model of `models` pulled by `name`, or by what the alias `name` of `store` stands for.
/// Nothing to report of the alias file here: [`store_path`], asked before, read it, and did.
pub(super) fn pulled_by<'a>(models: &'a [InstalledModel], store: &Path, name: &str) -> Option<&'a InstalledModel> {
    let alias = aliases_for_resolve(store, |_| {}).remove(name);
    pulled_model(models, alias.as_deref().unwrap_or(name))
}

/// The model of `models`, those of `store`, that `name` runs, in the order of
/// [`super::StoreScan::resolve_in_store`]: a tenant's by its name; else the one whose file is
/// where the name, or its alias, leads in the store ([`store_path`]); else the one listed by the
/// name; else the one it, or its alias, was pulled by.
pub fn named_model<'a>(models: &'a [InstalledModel], store: &Path, name: &str) -> Option<&'a InstalledModel> {
    let listed = models.iter().find(|model| model.name == name);
    if tenant_artifact_id(name).is_some() {
        return listed;
    }
    at_path(models, plain_file, &store_path(name, store)).or(listed).or_else(|| pulled_by(models, store, name))
}

#[cfg(test)]
mod tests;
