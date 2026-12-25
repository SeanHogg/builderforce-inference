#!/usr/bin/env node
// The ONE "skip if published, publish, tag" step for every npm package this repo ships
// (@seanhogg/bfi-node, @seanhogg/bfi-web).
//
//   node scripts/npm-publish.mjs <package-dir> <tag-prefix>
//   e.g. node scripts/npm-publish.mjs crates/bfi-node bfi-node-v   → tag bfi-node-v2026.12.23
//
// Needs NODE_AUTH_TOKEN (the NPM_TOKEN secret) and, to tag, a checkout with push rights.
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

/** `npm view <name>@<version> version` printed exactly this version ⇒ it is on npm. */
export function isPublished(viewOutput, version) {
  return String(viewOutput ?? '').trim() === version;
}

export function tagName(prefix, version) {
  if (!prefix || !version) throw new Error('tagName needs a tag prefix and a version');
  return `${prefix}${version}`;
}

/** Every `files` entry of package.json that is a literal path (globs are checked by the caller's build). */
export function missingFiles(files, exists) {
  return files.filter((f) => !/[*?[\]{}]/.test(f) && !exists(f));
}

function run(cmd, args, opts = {}) {
  return execFileSync(cmd, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'], ...opts });
}

function npmView(spec) {
  try {
    return run('npm', ['view', spec, 'version']);
  } catch (err) {
    // E404 = never published (the expected first-publish case). Anything else is a real failure.
    const text = `${err.stderr ?? ''}${err.stdout ?? ''}${err.message ?? ''}`;
    if (/E404|404 Not Found|is not in this registry/i.test(text)) return '';
    // stderr is inherited, so it is already in the log; do not swallow the failure.
    throw new Error(`npm view ${spec} failed: ${err.message}`);
  }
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

  if (isPublished(npmView(`${name}@${version}`), version)) {
    console.log(`${name}@${version} is already on npm — skipping publish`);
  } else {
    run('npm', ['publish', '--access', 'public', '--provenance'], { cwd: dir, stdio: 'inherit' });
    console.log(`published ${name}@${version}`);
  }

  // CI owns the release tag; skip only if it already exists on origin.
  const tag = tagName(prefix, version);
  if (run('git', ['ls-remote', '--tags', 'origin', `refs/tags/${tag}`]).trim()) {
    console.log(`${tag} already exists on origin — skipping tag`);
    return;
  }
  run('git', ['config', 'user.name', 'github-actions[bot]']);
  run('git', ['config', 'user.email', '41898282+github-actions[bot]@users.noreply.github.com']);
  run('git', ['tag', '-a', tag, '-m', tag, process.env.GITHUB_SHA ?? 'HEAD']);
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
