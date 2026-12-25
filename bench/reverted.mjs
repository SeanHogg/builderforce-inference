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
];

let missed = 0;
for (const [name, file, fixed, reverted, test, crate = 'bf-index'] of FIXES) {
  const source = readFileSync(file, 'utf8');
  if (source.split(fixed).length !== 2) throw new Error(`${name}: ${fixed} is not there once`);
  writeFileSync(file, source.replace(fixed, () => reverted));
  const r = spawnSync('cargo', ['test', '-p', crate, '--lib'], { encoding: 'utf8' });
  writeFileSync(file, source);
  const out = r.stdout + r.stderr;
  const failed = [...out.matchAll(/^test (\S+) \.\.\. FAILED/gm)].map((m) => m[1].split('::').at(-1));
  const seen = failed.includes(test);
  if (!seen) missed++;
  console.log(`\n=== ${name}: ${seen ? 'FAILS WITHOUT THE FIX' : 'NOT SEEN TO FAIL'}; failed: ${failed.join(', ') || 'none'}`);
  console.log(out.match(/^test result:.*/m)?.[0] ?? out.slice(-1500));
  const at = out.indexOf(`${test}' (`);
  if (at > 0) console.log(out.slice(at, at + 420).split('\nnote:')[0]);
}
process.exit(missed ? 1 : 0);
