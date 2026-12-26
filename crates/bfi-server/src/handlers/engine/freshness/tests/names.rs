//! A name that comes to lead to other files, none of those it was loaded from having changed:
//! an alias, a link, or a file by the very name.

use super::*;

impl Store {
    /// A second model of the store, `org--m/<file>`.
    fn add(&self, file: &str, text: &str) {
        write(&self.dir.path().join("org--m").join(file), text);
    }

    fn alias(&self, lines: &str) {
        rewrite_later(&self.dir.path().join("aliases.toml"), &format!("[aliases]\n{lines}\n"));
    }
}

#[test]
fn regression_an_alias_moved_to_another_model_serves_that_model() {
    let store = Store::new();
    store.add("Q8.gguf", "weights Q8!");
    store.served("q");
    store.alias("q = \"org--m/Q8.gguf\"");
    assert_eq!((store.served("q"), store.last_read(0)), (2, "weights Q8!".into()));
    let resolved = store.resolved.get();
    assert_eq!((store.served("q"), store.resolved.get()), (2, resolved), "and is kept, without asking the store");
    // A request that names none is for the same name.
    store.alias("q = \"org--m/Q4.gguf\"");
    assert_eq!((store.served(""), store.last_read(0)), (3, "weights one".into()));
}

#[test]
fn an_alias_file_changed_for_another_name_costs_one_resolution_and_no_load() {
    let store = Store::new();
    store.served("q");
    store.alias("q = \"org--m/Q4.gguf\"\nother = \"org--m/Q8.gguf\"");
    assert_eq!((store.served("q"), store.resolved.get()), (1, 2));
    assert_eq!((store.served("q"), store.resolved.get()), (1, 2), "the new alias file is the one it is held to");
}

#[test]
fn regression_each_name_of_an_engine_is_held_to_what_it_was_resolved_by() {
    // Kept for a second name that no alias decides, the engine still follows its first one's.
    let store = Store::new();
    store.add("Q8.gguf", "weights Q8!");
    store.served("q");
    assert_eq!(store.served("org--m/Q4.gguf"), 1, "the same file by its path");
    store.alias("q = \"org--m/Q8.gguf\"");
    assert_eq!((store.served("q"), store.last_read(0)), (2, "weights Q8!".into()));
    // And the other way: the alias is the second name.
    store.served("org--m/Q8.gguf");
    assert_eq!(store.served("org--m/Q4.gguf"), 3);
    store.alias("q = \"org--m/Q4.gguf\"");
    assert_eq!(store.served("q"), 3);
    store.alias("q = \"org--m/Q8.gguf\"");
    assert_eq!((store.served("q"), store.last_read(0)), (4, "weights Q8!".into()));
}

#[test]
fn regression_an_alias_that_comes_to_shadow_a_listed_name_is_followed() {
    let store = Store::new();
    store.add("Q8.gguf", "weights Q8!");
    let aliases = store.dir.path().join("aliases.toml");
    std::fs::remove_file(&aliases).unwrap();
    assert_eq!(store.served("Q4"), 1, "by its listed name: there is no alias file");
    write(&aliases, "[aliases]\nQ4 = \"org--m/Q8.gguf\"\n");
    assert_eq!((store.served("Q4"), store.last_read(0)), (2, "weights Q8!".into()));
    std::fs::remove_file(&aliases).unwrap();
    assert_eq!((store.served("Q4"), store.last_read(0)), (3, "weights one".into()), "nor once it is gone");
}

#[test]
fn regression_an_alias_whose_model_is_installed_later_is_followed() {
    let store = Store::new();
    store.alias("Q4 = \"org--m/Q8.gguf\"");
    assert_eq!((store.served("Q4"), store.last_read(0)), (1, "weights one".into()), "the alias leads nowhere yet");
    store.add("Q8.gguf", "weights Q8!");
    assert_eq!((store.served("Q4"), store.last_read(0)), (2, "weights Q8!".into()));
}

#[test]
fn regression_a_file_of_the_very_name_comes_before_its_alias() {
    let store = Store::new();
    store.served("q");
    write(&store.dir.path().join("q"), "weights q");
    assert_eq!((store.served("q"), store.last_read(0)), (2, "weights q".into()));
}

#[test]
fn regression_an_alias_file_changed_during_a_load_keeps_the_engine_of_the_same_file() {
    // regression: any change of it dropped the engine just loaded, and loaded the file again.
    let store = Store::new();
    let aliases = store.dir.path().join("aliases.toml");
    let next = "[aliases]\nq = \"org--m/Q4.gguf\"\nother = \"org--m/Q8.gguf\"\n";
    *store.after_read.borrow_mut() = Some(Box::new(move || rewrite_later(&aliases, next)));
    assert_eq!((store.served("q"), store.resolved.get()), (1, 2));
    assert_eq!((store.served("q"), store.resolved.get()), (1, 2), "and is held to the new alias file");
}

#[test]
fn regression_an_alias_moved_during_a_load_serves_the_model_it_moved_to() {
    let store = Store::new();
    store.add("Q8.gguf", "weights Q8!");
    let aliases = store.dir.path().join("aliases.toml");
    *store.after_read.borrow_mut() =
        Some(Box::new(move || rewrite_later(&aliases, "[aliases]\nq = \"org--m/Q8.gguf\"\n")));
    assert_eq!((store.served("q"), store.last_read(0)), (2, "weights Q8!".into()));
    assert!(!store.loaded_beside.get(), "the engine it does not lead to is dropped first");
    assert_eq!(store.served("q"), 2);
}

#[test]
fn regression_a_lookup_that_cannot_be_told_loads_once() {
    // regression: a lookup whose read fails never passes for unchanged, so the model just
    // loaded was loaded again. No system reads a path with a NUL in it.
    let store = Store::new();
    store.alias("q\0 = \"org--m/Q4.gguf\"");
    assert_eq!((store.served("q\0"), store.served("q\0")), (1, 1));
    assert_eq!(store.resolved.get(), 3, "and it is looked up again by each request");
}

#[cfg(unix)]
mod links {
    use super::*;

    #[test]
    fn regression_a_link_loop_by_the_very_name_is_no_file_and_costs_no_resolution() {
        // regression: it could not be told, so each request scanned the store.
        let store = Store::new();
        let link = store.dir.path().join("q");
        std::os::unix::fs::symlink("q", &link).unwrap();
        assert_eq!((store.served("q"), store.served("q")), (1, 1));
        assert_eq!(store.resolved.get(), 1);
        // A file in its place is the model of that name.
        std::fs::remove_file(&link).unwrap();
        write(&link, "weights q");
        assert_eq!((store.served("q"), store.last_read(0)), (2, "weights q".into()));
    }

    #[test]
    fn regression_a_link_inside_a_tenant_artifact_is_followed_for_it_and_its_adapter() {
        // The two versions have one size, and the manifest lists the link alone.
        for name in ["tenant/base", "tenant/lora"] {
            let store = Store::new();
            let dir = store.install("base", "gguf", None, &[("model.gguf", "tenant one")]);
            store.install_adapter();
            write(&dir.join("v1.gguf"), "tenant one");
            write(&dir.join("v2.gguf"), "tenant two");
            point(&dir.join("model.gguf"), &dir.join("v1.gguf"));
            assert_eq!((store.served(name), store.served(name)), (1, 1), "{name}");
            point(&dir.join("model.gguf"), &dir.join("v2.gguf"));
            assert_eq!((store.served(name), store.last_read(0)), (2, "tenant two".into()), "{name}");
            assert_eq!(store.served(name), 2, "{name}");
        }
    }

    /// Point `link` at `target`, atomically, as an installer would.
    fn point(link: &Path, target: &Path) {
        std::fs::create_dir_all(link.parent().unwrap()).unwrap();
        let next = link.with_extension("next");
        std::os::unix::fs::symlink(target, &next).unwrap();
        std::fs::rename(&next, link).unwrap();
    }

    /// Two GGUFs outside any store.
    fn targets() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let (one, two) = (dir.path().join("one.gguf"), dir.path().join("two.gguf"));
        write(&one, "linked one");
        write(&two, "linked two");
        (dir, one, two)
    }

    #[test]
    fn regression_a_store_link_pointed_at_another_file_serves_it_by_every_name() {
        let (_dir, one, two) = targets();
        for name in ["org--m/L.gguf", "L", "l"] {
            let store = Store::new();
            store.alias("l = \"org--m/L.gguf\"");
            let link = store.dir.path().join("org--m").join("L.gguf");
            point(&link, &one);
            assert_eq!((store.served(name), store.served(name)), (1, 1), "{name}");
            point(&link, &two);
            assert_eq!((store.served(name), store.last_read(0)), (2, "linked two".into()), "{name}");
            let resolved = store.resolved.get();
            assert_eq!((store.served(name), store.resolved.get()), (2, resolved), "{name}");
        }
    }

    #[test]
    fn regression_a_configured_link_pointed_at_another_file_serves_it() {
        let (dir, one, two) = targets();
        let link = dir.path().join("current.gguf");
        point(&link, &one);
        let store = Store::serving(ServerConfig { model_path: Some(link.clone()), ..ServerConfig::default() });
        assert_eq!((store.served("any"), store.served("any")), (1, 1));
        point(&link, &two);
        assert_eq!((store.served("any"), store.last_read(0)), (2, "linked two".into()));
        assert_eq!(store.served("any"), 2);
    }

    #[test]
    fn regression_an_adapter_follows_the_link_that_is_its_plain_base() {
        let (_dir, one, two) = targets();
        let store = Store::new();
        let link = store.dir.path().join("org--base").join("B.gguf");
        point(&link, &one);
        let lora = store.install_adapter();
        let manifest = std::fs::read_to_string(lora.join(MANIFEST_FILE)).unwrap();
        let mut manifest: serde_json::Value = serde_json::from_str(&manifest).unwrap();
        manifest.as_object_mut().unwrap().remove("adapterOf");
        manifest["base"] = serde_json::json!({ "hfRepo": "org/base", "revision": "main", "fingerprint": "sha256:ab" });
        write(&lora.join(MANIFEST_FILE), &manifest.to_string());
        assert_eq!((store.served("tenant/lora"), store.served("tenant/lora")), (1, 1));
        point(&link, &two);
        assert_eq!((store.served("tenant/lora"), store.last_read(0)), (2, "linked two".into()));
    }
}
