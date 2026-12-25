//! What a store scan does, counted for the tests that bound how it grows with the store
//! (`crate::test_work`). Outside tests each of these is nothing.

/// A call to the file system (a directory's listing is one).
#[inline(always)]
pub(crate) fn fs_call() {
    #[cfg(test)]
    crate::test_work::add(crate::test_work::Work::FsCall, 1);
}

/// An artifact directory resolved.
#[inline(always)]
pub(crate) fn artifact_dir() {
    #[cfg(test)]
    crate::test_work::add(crate::test_work::Work::ArtifactDir, 1);
}

/// A model or repo name looked at while looking for one.
#[inline(always)]
pub(crate) fn model_name() {
    #[cfg(test)]
    crate::test_work::add(crate::test_work::Work::ModelName, 1);
}
