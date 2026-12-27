#!/usr/bin/env node
// Read-only release checks shared by the cheap main-push gate and the post-build publisher.
import { spawnSync } from 'node:child_process';
import { appendFileSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

/** `npm view <name>@<version> version` printed exactly this version ⇒ it is on npm. */
export function isPublished(viewOutput, version) {
  return String(viewOutput ?? '').trim() === version;
}

/** npm's "this package/version does not exist" — the expected first-publish answer. */
export function isNotFound(text) {
  const code = String(text ?? '').match(/npm (?:error|ERR!) code (\S+)/i)?.[1];
  return code ? code === 'E404' : /\b404 Not Found\b/i.test(String(text ?? ''));
}

export function tagName(prefix, version) {
  if (!prefix || !version) throw new Error('tagName needs a tag prefix and a version');
  return `${prefix}${version}`;
}

/** stdout of a command, with stderr captured (and echoed) so failures can be classified. */
export function runCaptured(cmd, args, opts = {}) {
  const r = spawnSync(cmd, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], ...opts });
  if (r.error) throw r.error;
  if (r.stderr) process.stderr.write(r.stderr);
  return r;
}

/** `npm view <spec> <field>`: '' when the version does not exist, throws on any other failure. */
export function npmView(spec, field = 'version', exec = runCaptured) {
  const r = exec('npm', ['view', spec, field]);
  if (r.status === 0) {
    if (field === 'version' && !r.stdout?.trim()) throw new Error(`npm view ${spec} returned no version`);
    return r.stdout;
  }
  if (isNotFound(`${r.stderr}${r.stdout}`)) return '';
  throw new Error(`npm view ${spec} failed (exit ${r.status}): ${r.stderr}`);
}

export function versionPublished({ name, version }, exec = runCaptured) {
  const spec = name + '@' + version;
  const answer = npmView(spec, 'version', exec);
  if (answer === '') return false;
  if (!isPublished(answer, version)) throw new Error('Unexpected npm version for ' + spec);
  return true;
}

export function remoteTagExists(tag, exec = runCaptured) {
  const r = exec('git', ['ls-remote', '--tags', '--refs', 'origin', 'refs/tags/' + tag]);
  if (r.status !== 0) throw new Error('Cannot check release tag ' + tag + ' on origin');
  return Boolean(r.stdout.trim());
}

export function needsBuild(pkg, prefix, exec = runCaptured) {
  return !versionPublished(pkg, exec) || !remoteTagExists(tagName(prefix, pkg.version), exec);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [dir, prefix] = process.argv.slice(2);
  if (!dir || !prefix) throw new Error('usage: node scripts/npm-detect.mjs <package-dir> <tag-prefix>');
  const pkg = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8'));
  const build = needsBuild(pkg, prefix);
  console.log(pkg.name + '@' + pkg.version + (build ? ' needs a release build' : ' is published and tagged'));
  appendFileSync(process.env.GITHUB_OUTPUT, 'build=' + build + '\n');
}
