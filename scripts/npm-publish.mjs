#!/usr/bin/env node
// The ONE "verify, skip if published, publish, tag" step for every npm package this repo ships
// (@seanhogg/bfi-node, @seanhogg/bfi-web).
//
//   node scripts/npm-publish.mjs <package-dir> <tag-prefix>
//   e.g. node scripts/npm-publish.mjs crates/bfi-node bfi-node-v   → tag bfi-node-v2026.12.23
//
// Needs NODE_AUTH_TOKEN (the NPM_TOKEN secret) and, to tag, a checkout with push rights.
// NPM_PROVENANCE=false drops `--provenance` (e.g. a private fork).
// A package dir may hold `platforms.json` ({"platforms":[…]}); a `files` glob such as
// `bfi_node.*.node` is then expanded to one required file per platform.
// LICENSE and THIRD_PARTY_NOTICES are copied from the repository root into the package dir first
// (gitignored there); package.json `files` names both, so the checks below require them. The second must be the one
// the build jobs made (rust-std-notices.mjs collect), with the notices of the Rust standard library.
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync, rmSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { copyNotices, REPO_ROOT } from './notices.mjs';
import { requireStd } from './rust-std-notices.mjs';

/** `npm view <name>@<version> version` printed exactly this version ⇒ it is on npm. */
export function isPublished(viewOutput, version) {
  return String(viewOutput ?? '').trim() === version;
}

/** npm's "this package/version does not exist" — the expected first-publish answer. */
export function isNotFound(text) {
  return /E404|404 Not Found|is not in this registry/i.test(String(text ?? ''));
}

export function tagName(prefix, version) {
  if (!prefix || !version) throw new Error('tagName needs a tag prefix and a version');
  return `${prefix}${version}`;
}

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

/** stdout of a command, with stderr captured (and echoed) so failures can be classified. */
function runCaptured(cmd, args, opts = {}) {
  const r = spawnSync(cmd, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], ...opts });
  if (r.error) throw r.error;
  if (r.stderr) process.stderr.write(r.stderr);
  return r;
}

/**
 * Which commit the release tag points at: the one being published now, or — when the version was
 * already on npm — the commit it was published from (`gitHead`). null ⇒ do not tag.
 */
export function tagTarget({ alreadyPublished, gitHead, sha }) {
  if (!alreadyPublished) return sha || 'HEAD';
  return String(gitHead ?? '').trim() || null;
}

/** `npm view <spec> <field>`: '' when the version does not exist, throws on any other failure. */
export function npmView(spec, field = 'version', exec = runCaptured) {
  const r = exec('npm', ['view', spec, field]);
  if (r.status === 0) return r.stdout;
  if (isNotFound(`${r.stderr}${r.stdout}`)) return '';
  throw new Error(`npm view ${spec} failed (exit ${r.status}): ${r.stderr}`);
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

/** LICENSE and THIRD_PARTY_NOTICES of `from` in the package; throws when the second is the committed file, not a build's. */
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

function main() {
  const [dirArg, prefix] = process.argv.slice(2);
  if (!dirArg || !prefix) {
    console.error('usage: node scripts/npm-publish.mjs <package-dir> <tag-prefix>');
    process.exit(2);
  }
  if (!process.env.NODE_AUTH_TOKEN) {
    console.error('::error::NPM_TOKEN secret is empty — add the repository secret NPM_TOKEN (npm token with read-write on the @seanhogg scope).');
    process.exit(1);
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
  const alreadyPublished = isPublished(npmView(spec), version);
  if (alreadyPublished) {
    console.log(`::warning::${name} version ${version} already published; bump the version to publish`);
  } else {
    run('npm', publishArgs(process.env), { cwd: dir, stdio: 'inherit' });
    console.log(`published ${name}@${version}`);
  }

  // CI owns the release tag; skip only if it already exists on origin.
  const tag = tagName(prefix, version);
  if (run('git', ['ls-remote', '--tags', 'origin', `refs/tags/${tag}`]).trim()) {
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
