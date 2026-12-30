//! Where a store and its tenant folder really are. `<store>/tenant` may itself be a link (the
//! artifacts moved to another drive), so a resolved tenant file need not lie under the store.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::manifest::{tally, under_store_tenant, TENANT_DIR};

pub(super) struct StoreRoot {
    /// The canonical store folder.
    root: PathBuf,
    /// What `<store>/tenant` leads to, canonical, when there is one.
    tenant: Option<PathBuf>,
}

impl StoreRoot {
    pub(super) fn of(store: &Path) -> Result<Self> {
        tally::fs_call();
        let root = bf_home::canonicalize(store).with_context(|| format!("read {}", store.display()))?;
        let tenant_dir = store.join(TENANT_DIR);
        tally::fs_call();
        let tenant = match bf_home::canonicalize(&tenant_dir) {
            Ok(real) => Some(real),
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => return Err(e).with_context(|| format!("read {}", tenant_dir.display())),
        };
        Ok(Self { root, tenant })
    }

    pub(super) fn holds(&self, real: &Path) -> bool {
        real.starts_with(&self.root)
    }

    pub(super) fn tenant(&self) -> Option<&Path> {
        self.tenant.as_deref()
    }

    /// Whether the canonical path `real` is a tenant's: under the store's tenant folder by
    /// name ([`under_store_tenant`]), or under what that folder links to. The ONE check of a
    /// resolved path, for the walk and for a request name.
    pub(super) fn is_tenants(&self, real: &Path) -> bool {
        under_store_tenant(real, &self.root) || self.tenant().is_some_and(|tenant| real.starts_with(tenant))
    }

    /// The tenant folder as a walk of `store` meets it, when it lies in the store: a linked
    /// one may lead to a folder of another name there.
    pub(super) fn tenant_in(&self, store: &Path) -> Option<PathBuf> {
        self.tenant()?.strip_prefix(&self.root).ok().map(|below| store.join(below))
    }
}
