// Throwaway: takes one fix out at a time and shows that its regression test fails without it.
import { spawnSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';

const I = 'crates/bf-index/src/index/';
const FIXES = [
  ['2a two services', `${I}clean_up.rs`, '*v == version || *c == contents', '{ let _ = c; *v == version }', 'regression_two_services_that_only_clean_up_do_not_keep_an_old_file_large'],
  ['1 old column', 'crates/bf-index/src/store/clean_up.rs', 'count > c || highest > h', '(count, highest) != (c, h)', 'regression_an_edit_by_this_release_does_not_keep_the_old_column'],
  ['2b follow', `${I}follow.rs`, 'self.take_over();', 'self.changed();', 'regression_taking_over_a_change_writes_nothing'],
  ['3 pending', `${I}vectors.rs`, 'total += stored;', 'total += stored; if stored == 0 { break; }', 'regression_a_text_that_changed_while_it_was_embedded_is_embedded_again'],
  ['4 in use', `${I}follow.rs`, 'self.recipe.get() {', 'self.recipe.get().filter(|_| false) {', 'regression_following_the_tree_says_that_the_vectors_are_in_use'],
  ['5 no change', `${I}follow.rs`, 'touched > 0 || foreign || !settled', 'touched > 0 || foreign || !settled || true', 'an_event_without_a_change_does_not_look_for_missing_vectors'],
  ['cap', `${I}clean_up.rs`, '!alone || space.total_bytes > WHOLE_VACUUM_BYTES', '!alone', 'regression_a_large_old_file_is_never_locked_to_shrink_it'],
  ['3 round', 'crates/bf-context/src/registry.rs', 'index.embed_or_report();\n    }\n    clean_up(index);', '}\n    clean_up(index);', 'regression_a_round_tries_again_to_embed', 'bf-context'],
  ['6 twice', `${I}vectors.rs`, 'self.embedding.run(|| self.embed_all())', 'self.embed_all().map(Some)', 'regression_a_round_and_a_change_beside_a_first_embedding_embed_nothing_twice', 'bf-context'],
  ['6 meanwhile', `${I}one_at_a_time.rs`, '+= work()?;', '+= work()?;\n            self.asked.store(false, Ordering::SeqCst);', 'regression_work_asked_for_while_it_runs_is_done_once_more_and_not_beside_it'],
  ['6 complaint', `${I}vectors.rs`, 'Ok(None) => return,', 'Ok(None) => None,', 'regression_a_call_beside_a_running_one_leaves_its_phase_and_complaint_alone'],
  ['7 log', 'crates/bf-index/src/store/clean_up.rs', 'conn.busy_timeout(LOG_WAIT)?;', 'let _ = LOG_WAIT;', 'regression_writing_the_log_back_does_not_wait_for_another_process'],
  ['8 wait', `${I}vectors.rs`, 'self.embedding.wait_and_run(|| self.embed_all())', 'self.embedding.run(|| self.embed_all()).map(|n| n.unwrap_or(0))', 'regression_a_call_that_waits_returns_when_everything_is_embedded', 'bf-context'],
  ['8 exit code', 'crates/bf-context/src/main.rs', 'embedded.context("indexed without embeddings")?;', 'let _ = embedded.context("indexed without embeddings");', 'regression_a_model_that_cannot_be_read_ends_it_with_an_error', 'bf-context'],
  ['9 in use', 'crates/bf-context/src/registry/removal.rs', 'closing.iter().any(|(of, index)| of == root && index.strong_count() > 0)', 'false', 'regression_an_index_in_use_is_reported_and_deleted_later', 'bf-context'],
  ['9 round', 'crates/bf-context/src/registry/removal.rs', 'if let Err(e) = self.delete_index(&root) {', 'if let Err(e) = Ok::<(), anyhow::Error>(()) {', 'regression_a_round_deletes_what_a_removal_had_to_leave', 'bf-context'],
  ['9 again', 'crates/bf-context/src/registry/removal.rs', 'Ok(Deletion::OpenedAgain) => bail!("{} was added again meanwhile, and keeps its index", root.display()),', 'Ok(Deletion::OpenedAgain) => anyhow!("opened again"),', 'regression_a_workspace_added_again_during_its_removal_stays_and_the_removal_ends', 'bf-context'],
  ['9 batch', `${I}vectors.rs`, 'if self.is_closed() {', 'if false {', 'a_removal_during_an_embedding_ends_it_after_the_batch', 'bf-context'],
  ['9 scan', 'crates/bf-index/src/index.rs', 'if self.is_closed() {', 'if false {', 'a_closed_index_ends_its_scan_and_forgets_no_file'],
  ['10 gap', 'crates/bf-context/src/registry/removal.rs', 'self.open.store(workspaces.len(), Ordering::SeqCst);', 'self.open.store(workspaces.len(), Ordering::SeqCst); drop(workspaces);', 'regression_a_removal_shows_no_moment_without_the_workspace_and_without_its_index_in_use', 'bf-context'],
  ['10 lock', 'crates/bf-context/src/saved_list.rs', 'match lock.try_lock() {', 'match Ok::<(), TryLockError>(()) {', 'regression_processes_that_add_at_once_lose_nothing', 'bf-context'],
  ['10 unreadable', 'crates/bf-context/src/saved_list.rs', 'let roots = serde_json::from_slice(&text);', 'if serde_json::from_slice::<Vec<PathBuf>>(&text).is_err() { return Ok(None); }\n        let roots = serde_json::from_slice(&text);', 'regression_nothing_is_deleted_or_taken_off_while_the_list_is_damaged', 'bf-context'],
  ['10 index', 'crates/bf-context/src/saved_list.rs', 'if new {', 'if new { roots.clear();', 'regression_indexing_a_folder_keeps_the_other_workspaces_on_the_list', 'bf-context'],
  ['10 remove', 'crates/bf-context/src/saved_list.rs', 'roots.retain(|r| r != root);', 'roots.retain(|r| r != root && r.is_dir());', 'regression_removing_a_workspace_takes_only_that_one_off_the_list', 'bf-context'],
  ['11 order', 'crates/bf-context/src/registry/removal.rs', 'let saved = self.saved.remove(&root);', 'drop(workspaces); let saved = self.saved.remove(&root);', 'regression_the_saved_list_changes_before_anyone_finds_the_workspace_gone', 'bf-context'],
  ['11 restart', 'crates/bf-context/src/registry/removal.rs', 'if paths::index_db(&self.data_dir, &root).exists() {', 'if false {', 'regression_what_a_removal_had_to_leave_is_deleted_after_a_restart', 'bf-context'],
  ['11 listed', 'crates/bf-context/src/saved_list.rs', 'if self.look()?.iter().any(|r| r == root) {', 'if self.look()?.iter().any(|r| r == root) && false {', 'regression_a_round_keeps_an_index_that_another_process_has_added_again', 'bf-context'],
  ['11 changed', 'crates/bf-context/src/registry/removal.rs', 'if !self.leftovers.unchanged(', 'if false && !self.leftovers.unchanged(', 'regression_a_round_leaves_a_file_that_somebody_writes_to', 'bf-context'],
  ['11 spelling', 'crates/bf-context/src/registry/removal.rs', 'let root = paths::canonical_root_or_gone(root);', 'let root = paths::canonical_root(root).unwrap_or_else(|_| root.to_path_buf());', 'regression_the_index_of_a_deleted_folder_is_found_by_another_spelling_of_the_path', 'bf-context'],
  ['11 not found', 'crates/bf-context/src/main.rs', 'if out["removed"] == false {', 'if false {', 'regression_a_removal_that_finds_no_index_says_which_path_it_looked_for', 'bf-context'],
  ['11 not saved', 'crates/bf-context/src/registry.rs', 'eprintln!("bf-context: {} is indexed, but', 'if false { eprintln!("{} {e:#}", root.display()); }\n                let _ = format!("bf-context: {} is indexed, but', 'regression_a_list_that_cannot_be_changed_is_reported', 'bf-context'],
  ['11 orphans', `${I}clean_up.rs`, 'while !self.is_closed() {\n            let looked', 'loop {\n            let looked', 'regression_a_closed_index_ends_its_clean_up'],
  ['11 unused', `${I}clean_up.rs`, 'while !self.is_closed() {\n                let n =', 'loop {\n                let n =', 'regression_a_closed_index_ends_its_clean_up'],
  ['11 column', `${I}clean_up.rs`, 'while !self.is_closed() {\n            let last', 'loop {\n            let last', 'regression_a_closed_index_ends_its_clean_up'],
  ['12 again', 'crates/bf-context/src/registry.rs', 'Ok(_) => self.leftovers.forget(&root),', 'Ok(_) => {}', 'regression_a_workspace_added_again_is_no_longer_to_be_deleted', 'bf-context'],
  ['12 aside', 'crates/bf-context/src/saved_list.rs', '(Err(e), Some(known)) if e.is::<serde_json::Error>() => {', '(Err(e), Some(known)) if false && e.is::<serde_json::Error>() => {', 'regression_a_damaged_list_is_kept_aside_and_the_new_one_has_every_open_workspace', 'bf-context'],
  ['12 every', 'crates/bf-context/src/registry.rs', 'self.saved.add_to(ws.keys().cloned().collect(), &root)', 'self.saved.add(&root)', 'regression_a_damaged_list_is_kept_aside_and_the_new_one_has_every_open_workspace', 'bf-context'],
  ['12 undo', 'crates/bf-context/src/registry.rs', 'matches!(listed, Ok(true))', 'listed.is_ok()', 'a_failed_opening_takes_off_the_list_only_what_it_put_there', 'bf-context'],
  ['12 stuck', 'crates/bf-context/src/saved_list.rs', 'Err(TryLockError::WouldBlock) if Instant::now() < until =>', 'Err(TryLockError::WouldBlock) =>', 'regression_a_process_that_keeps_the_lock_stops_nobody_for_good', 'bf-context'],
  ['12 health', 'crates/bf-context/src/registry.rs', 'self.open.load(Ordering::SeqCst)', 'self.workspaces.lock().unwrap().len()', 'regression_the_health_is_told_while_the_saved_list_is_locked', 'bf-context'],
  ['13 copy', 'crates/bf-context/src/saved_list.rs', 'copy = Some(self.keep_copy()?);', 'copy = Some(self.keep_copy()?); fs::remove_file(&self.file)?;', 'regression_a_damaged_list_stays_until_the_new_one_is_written', 'bf-context'],
  ['13 gone', 'crates/bf-context/src/saved_list.rs', '(Ok(None), Some(known)) => known,', '(Ok(None), Some(_)) => Vec::new(),', 'regression_a_list_that_is_gone_starts_again_with_every_open_workspace', 'bf-context'],
  ['13 moment', 'crates/bf-context/src/saved_list.rs', 'std::thread::sleep(HALF_WRITTEN);\n        self.load_once()', 'self.load_once()', 'regression_a_list_that_an_old_release_is_writing_is_read_a_moment_later', 'bf-context'],
  ['13 texts', 'crates/bf-context/src/registry/leftovers.rs', 'SavedList::with_texts(file, REMOVED)', '{ let _ = REMOVED; SavedList::new(file) }', 'regression_a_damaged_list_that_is_replaced_says_what_that_means', 'bf-context'],
  ['13 round', 'crates/bf-context/src/registry.rs', 'self.unlisted.lock().unwrap().push(root.clone());', '', 'regression_a_round_lists_the_workspaces_that_could_not_be_listed_before', 'bf-context'],
  ['14 note removed', 'crates/bf-context/src/registry/removal.rs', 'self.unlisted.lock().unwrap().retain(|r| *r != root);', '', 'regression_an_old_note_does_not_undo_a_removal_by_another_process', 'bf-context'],
  ['14 note listed', 'crates/bf-context/src/registry.rs', 'self.unlisted.lock().unwrap().retain(|r| *r != root);', '', 'regression_an_old_note_does_not_undo_a_removal_by_another_process', 'bf-context'],
  ['14 waits', 'crates/bf-context/src/saved_list.rs', 'if self.look().is_ok_and(', 'if self.read().is_ok_and(', 'regression_opening_many_workspaces_waits_for_a_damaged_list_no_more_often_than_opening_one', 'bf-context'],
  ['14 once', 'crates/bf-context/src/registry/leftovers.rs', 'if !self.told.swap(true, Ordering::SeqCst) {', 'if !self.told.swap(true, Ordering::SeqCst) || true {', 'regression_a_damaged_list_is_reported_once_and_not_for_each_workspace', 'bf-context'],
  ['14 not known', 'crates/bf-context/src/registry/leftovers.rs', 'return self.unreadable(&e);', '', 'regression_a_damaged_list_is_reported_once_and_not_for_each_workspace', 'bf-context'],
  ...(process.platform === 'win32' ? [
    ['12 drive', 'crates/bf-context/src/registry/removal.rs', 'known.find(|known| *known == root)', 'known.find(|known| *known == root && false)', 'regression_a_drive_letter_in_the_other_case_finds_the_index', 'bf-context'],
    ['9 as before', 'crates/bf-context/src/registry/removal.rs', 'match self.delete_index(&root) {', 'match Ok::<Deletion, anyhow::Error>(Deletion::Done(std::fs::remove_file(paths::index_db(&self.data_dir, &root)).is_ok())) {', 'regression_a_removed_workspace_leaves_no_index_file', 'bf-context'],
    ['9 not told', 'crates/bf-context/src/registry/removal.rs', 'Err(e) => return Err(e).with_context(', 'Err(e) if e.kind() != ErrorKind::NotFound => return Ok(deleted),\n                Err(e) => return Err(e).with_context(', 'regression_a_file_that_another_process_has_open_is_reported', 'bf-context'],
  ] : []),
];

let missed = 0;
for (const [name, file, fixed, reverted, test, crate = 'bf-index'] of FIXES) {
  // Only the entries of the saved lists: the rest did not change.
  if (!/^1[0-4] /.test(name)) continue;
  const source = readFileSync(file, 'utf8').replaceAll('\r\n', '\n');
  if (source.split(fixed).length !== 2) throw new Error(`${name}: ${fixed} is not there once`);
  writeFileSync(file, source.replace(fixed, () => reverted));
  const r = spawnSync('cargo', ['test', '-p', crate, ...(crate === 'bf-index' ? ['--lib'] : ['--no-fail-fast'])], { encoding: 'utf8' });
  writeFileSync(file, source);
  const out = r.stdout + r.stderr;
  const failed = [...out.matchAll(/^test (\S+) \.\.\. FAILED/gm)].map((m) => m[1].split('::').at(-1));
  const seen = failed.includes(test);
  if (!seen) missed++;
  console.log(`\n=== ${name}: ${seen ? 'FAILS WITHOUT THE FIX' : 'NOT SEEN TO FAIL'}; failed: ${failed.join(', ') || 'none'}`);
  console.log(out.match(/^test result: FAILED.*/m)?.[0] ?? out.slice(-1500));
  const at = out.indexOf(`${test}' (`);
  if (at > 0) console.log(out.slice(at, at + 420).split('\nnote:')[0]);
}
process.exit(missed ? 1 : 0);
