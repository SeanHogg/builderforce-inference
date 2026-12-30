#!/usr/bin/env node
// The ONE "verify, skip if published, publish, tag" step for every npm package this repo ships
// (@seanhogg/bfi-node, @seanhogg/bfi-web).
//
//   node scripts/npm-publish.mjs <package-dir> <tag-prefix>
//   e.g. node scripts/npm-publish.mjs crates/bfi-node bfi-node-v   → tag bfi-node-v2026.12.23
//
// Only a new publish needs credentials: npm Trusted Publishing (a job with id-token: write) or
// NODE_AUTH_TOKEN, which npm falls back to. Tagging needs a checkout with push rights.
// NPM_PROVENANCE=false drops `--provenance` (e.g. a private fork).
// A package dir may hold `platforms.json` ({"platforms":[…]}); a `files` glob such as
// `bfi_node.*.node` is then expanded to one required file per platform.
// LICENSE, THIRD_PARTY_NOTICES and NOTICE.md are copied from the repository root into the package dir first
// (gitignored there); package.json `files` names all three, so the checks below require them.
// THIRD_PARTY_NOTICES must be the one the build jobs made (rust-std-notices.mjs collect), with the notices of the Rust standard library.
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync, rmSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { copyNotices, REPO_ROOT } from './notices.mjs';
import { requireStd } from './rust-std-notices.mjs';
import { npmView, tagName, runCaptured, versionPublished, remoteTagExists } from './npm-detect.mjs';

/** Expand `*` entries into one path per platform; literal entries pass through. */
export function expandPlatformGlobs(files, platforms) {
  return files.flatMap((f) => (f.includes('*') ? platforms.map((p) => f.replace('*', p)) : [f]));
}

/** Entries (already expanded) that do not exist. */
export function missingFiles(files, exists) {
  return files.filter((f) => !exists(f));
}

/** Expected entries absent from `npm pack`'s file list; a directory entry needs any file under it. */
export function missingFromPack(expected, packedPaths) {
  return expected.filter(
    (e) => !packedPaths.some((p) => p === e || p.startsWith(`${e.replace(/\/$/, '')}/`)),
  );
}

/** wasm-pack writes `<out>/.gitignore` = `*`, which npm honours and so packs nothing. */
export function strayGitignores(files) {
  return [...new Set(files.filter((f) => f.includes('/')).map((f) => `${f.split('/')[0]}/.gitignore`))];
}

export function publishArgs(env) {
  const args = ['publish', '--access', 'public'];
  if (env.NPM_PROVENANCE !== 'false') args.push('--provenance');
  return args;
}

function run(cmd, args, opts = {}) {
  const r = spawnSync(cmd, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'], ...opts });
  if (r.error) throw r.error;
  if (r.status !== 0) throw new Error(`${cmd} ${args.join(' ')} exited ${r.status}`);
  return r.stdout ?? '';
}

/**
 * Which commit the release tag points at: the one being published now, or — when the version was
 * already on npm — the commit it was published from (`gitHead`). null ⇒ do not tag.
 */
export function tagTarget({ alreadyPublished, gitHead, sha }) {
  if (!alreadyPublished) return sha || 'HEAD';
  return String(gitHead ?? '').trim() || null;
}

/** A full lowercase commit sha: the only `gitHead` that may reach a git command line. */
export function isCommitSha(text) {
  return /^[0-9a-f]{40}$/.test(String(text ?? ''));
}

/** git's "origin does not have this commit" — it was published from a commit never pushed. */
export function isNotOnRemote(text) {
  return /not our ref|unadvertised object|couldn't find remote ref/i.test(String(text ?? ''));
}

/** Fetch one commit into a depth-1 checkout. false ⇒ origin does not have it; throws on any other failure. */
export function fetchCommit(sha, exec = runCaptured) {
  const r = exec('git', ['fetch', '--no-tags', '--depth=1', 'origin', sha]);
  if (r.status === 0) return true;
  if (isNotOnRemote(r.stderr)) return false;
  throw new Error(`git fetch ${sha} failed (exit ${r.status}): ${r.stderr}`);
}

/**
 * The commit to tag, present in this checkout: `{ target }`, or `{ target: null, reason }` when
 * the published version has no commit a tag can point at.
 */
export function resolveTagTarget({ alreadyPublished, spec, sha }, exec = runCaptured) {
  const gitHead = alreadyPublished ? npmView(spec, 'gitHead', exec) : '';
  const target = tagTarget({ alreadyPublished, gitHead, sha });
  if (!alreadyPublished) return { target };
  if (!target) return { target: null, reason: 'has no gitHead' };
  if (!isCommitSha(target)) return { target: null, reason: `has a gitHead that is not a commit sha (${JSON.stringify(target)})` };
  if (!fetchCommit(target, exec)) return { target: null, reason: `was published from ${target}, which was never pushed to origin` };
  return { target };
}

/** The BFI_NOTICES of `from` in the package; throws when THIRD_PARTY_NOTICES is the committed file, not a build's. */
export function addNotices(dir, from = REPO_ROOT) {
  requireStd('THIRD_PARTY_NOTICES', readFileSync(join(from, 'THIRD_PARTY_NOTICES'), 'utf8'));
  copyNotices(dir, from);
}

function expectedFiles(dir, pkg) {
  const platformsPath = join(dir, 'platforms.json');
  const platforms = existsSync(platformsPath)
    ? JSON.parse(readFileSync(platformsPath, 'utf8')).platforms
    : [];
  if ((pkg.files ?? []).some((f) => f.includes('*')) && platforms.length === 0) {
    throw new Error(`${pkg.name}: package.json files has a glob but ${platformsPath} lists no platforms`);
  }
  return expandPlatformGlobs(pkg.files ?? [], platforms);
}

/** Recheck after the build. An intervening publish leaves only tag recovery. */
export function publishIfMissing({ name, version }, dir, env, exec = runCaptured, publish = run) {
  if (versionPublished({ name, version }, exec)) return false;
  if (!env.NODE_AUTH_TOKEN?.trim() && !env.ACTIONS_ID_TOKEN_REQUEST_URL?.trim()) {
    throw new Error('A new npm publish requires Trusted Publishing (a job with id-token: write) or the NPM_TOKEN secret, and neither is there.');
  }
  publish('npm', publishArgs(env), { cwd: dir, stdio: 'inherit' });
  return true;
}

function main() {
  const [dirArg, prefix] = process.argv.slice(2);
  if (!dirArg || !prefix) {
    console.error('usage: node scripts/npm-publish.mjs <package-dir> <tag-prefix>');
    process.exit(2);
  }
  const dir = resolve(dirArg);
  const pkg = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8'));
  const { name, version } = pkg;

  addNotices(dir);
  const expected = expectedFiles(dir, pkg);
  for (const g of strayGitignores(expected)) rmSync(join(dir, g), { force: true });
  const missing = missingFiles(expected, (f) => existsSync(join(dir, f)));
  if (missing.length) throw new Error(`${name} publish aborted — missing files: ${missing.join(', ')}`);

  const packRun = runCaptured('npm', ['pack', '--dry-run', '--json'], { cwd: dir });
  if (packRun.status !== 0) throw new Error(`${name} publish aborted — npm pack failed (exit ${packRun.status}): ${packRun.stderr}`);
  const pack = JSON.parse(packRun.stdout);
  const notPacked = missingFromPack(expected, (pack[0]?.files ?? []).map((f) => f.path));
  if (notPacked.length) throw new Error(`${name} publish aborted — npm pack would omit: ${notPacked.join(', ')}`);

  const spec = `${name}@${version}`;
  const alreadyPublished = !publishIfMissing(pkg, dir, process.env);
  if (alreadyPublished) {
    console.log(`::warning::${name} version ${version} already published; bump the version to publish`);
  } else {
    console.log(`published ${name}@${version}`);
  }

  // CI owns the release tag; skip only if it already exists on origin.
  const tag = tagName(prefix, version);
  if (remoteTagExists(tag)) {
    console.log(`${tag} already exists on origin — skipping tag`);
    return;
  }
  const { target, reason } = resolveTagTarget({ alreadyPublished, spec, sha: process.env.GITHUB_SHA });
  if (!target) {
    console.log(`::warning::${spec} is on npm but ${reason}, so ${tag} cannot be placed on the published commit — not tagging`);
    return;
  }
  run('git', ['config', 'user.name', 'github-actions[bot]']);
  run('git', ['config', 'user.email', '41898282+github-actions[bot]@users.noreply.github.com']);
  run('git', ['tag', '-a', tag, '-m', tag, target]);
  run('git', ['push', 'origin', `refs/tags/${tag}`]);
  console.log(`tagged ${tag}`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    main();
  } catch (err) {
    console.error(`::error::${err.message}`);
    process.exit(1);
  }
}
