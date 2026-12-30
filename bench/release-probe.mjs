// Which public models a bfi build that people have runs (.github/workflows/release-probe.yml):
// the released CLI, or the bfi-node / bfi-web builds vendored in the app. Per model, one prompt,
// with its exit code, first text and error. The builds are run as they are, never rebuilt. Only
// that a model ran is checked, not what it said: whether the numbers are right is arch-parity's.
//
// Run: node bench/release-probe.mjs --kind cli --bin <bfi> --label <release tag>
//        --models "qwen3 qwen35" --required "qwen3" [--dir models] [--out probe-out]
//      --kind node --bin <packages/bfi-node>, --kind web --bin <packages/bfi-web[/threads]>
// Exits 1 when a required model does not run. The others are only reported, and so is a build that
// answers and never exits.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { fetchModel, pickModels, sha256 } from './models.mjs';
import { runProbe } from './run-probe.mjs';

const PROMPT = 'The capital of France is';
const TIMEOUT_MS = 900_000;
const HELP_TIMEOUT_MS = 60_000;
const script = (name) => join(dirname(fileURLToPath(import.meta.url)), name);

/** Per kind of build: the file it is known by, and the command that answers a prompt on a GGUF. */
export const KINDS = {
  cli: { binary: (bin) => bin, command: (bin, gguf, flags = []) => [resolve(bin), ['run', gguf, PROMPT, ...flags]] },
  node: {
    binary: (bin) => join(bin, `bfi_node.${process.platform}-${process.arch}.node`),
    command: (bin, gguf) => [process.execPath, [script('probe-node.mjs'), bin, gguf, PROMPT]],
  },
  web: {
    binary: (bin) => join(bin, 'bfi_web_bg.wasm'),
    command: (bin, gguf) => [process.execPath, [script('probe-web.mjs'), bin, gguf, PROMPT]],
  },
};

export function parseProbeArgs(argv) {
  const o = { kind: '', bin: '', label: '', models: '', required: '', dir: 'models', out: 'probe-out' };
  for (let i = 0; i < argv.length; i += 2) {
    const key = argv[i].replace(/^--/, '');
    if (!(key in o) || key === argv[i]) throw new Error(`unknown argument ${argv[i]}`);
    if (argv[i + 1] === undefined) throw new Error(`missing value for ${argv[i]}`);
    o[key] = argv[i + 1];
  }
  if (!(o.kind in KINDS) || !o.bin) throw new Error(`--bin and a --kind of ${Object.keys(KINDS).join(', ')} are required`);
  const [models, required] = [o.models, o.required].map((names) => names.split(/\s+/).filter(Boolean));
  const absent = required.filter((name) => !models.includes(name));
  if (absent.length) throw new Error(`required but not in --models: ${absent.join(', ')}`);
  return { ...o, models: pickModels(models), required };
}

/**
 * The commit a vendored `binary` was built from, by the SOURCE.json beside it or one directory
 * up; null without one. Throws when that file does not list this hash.
 */
export function sourceCommit(binary, hash) {
  const near = [dirname(binary), dirname(dirname(binary))].find((d) => existsSync(join(d, 'SOURCE.json')));
  if (!near) return null;
  const source = JSON.parse(readFileSync(join(near, 'SOURCE.json'), 'utf8'));
  const platform = Object.values(source.platforms ?? {}).find((p) => p.sha256 === hash);
  if (platform) return platform.commit;
  const files = source.files ?? {};
  const file = Object.keys(files).find((name) => files[name] === hash);
  if (!file) throw new Error(`${binary} has SHA256 ${hash}, which its SOURCE.json does not list`);
  return (file.startsWith('threads/') && source.threadsCommit) || source.commit;
}

/**
 * `--raw` for a CLI whose `run --help` lists it, so that its answer is greedy and not empty by
 * chance. An older release has no such option, and is greedy without it.
 */
export async function runFlags({ kind, bin }, run = runProbe) {
  if (kind !== 'cli') return [];
  const { out } = await run(resolve(bin), ['run', '--help'], process.env, HELP_TIMEOUT_MS, { name: 'run --help' });
  return /^\s+--raw(\s|$)/m.test(out) ? ['--raw'] : [];
}

/** One model's run: `ran` when it printed text and exited 0, or was `killed` because it did not exit (run-probe.mjs). */
export async function probe({ kind, bin, flags }, name, gguf, run = runProbe) {
  const { code, out, err, seconds, killed } = await run(...KINDS[kind].command(bin, gguf, flags), process.env, TIMEOUT_MS, { name: `${name}, ${kind}` });
  return { name, file: basename(gguf), code, seconds, killed, stdout: out, stderr: err, ran: code === 0 && out.trim() !== '' };
}

const cell = (text) => text.trim().replace(/\s+/g, ' ').replace(/\|/g, '/').slice(0, 300) || '-';

export function toMarkdown(results, { label, kind, hash, commit, required }) {
  const rows = results.map((r) => {
    const failure = r.stderr.split('\n').filter((l) => /error/i.test(l)).join(' ');
    const outcome = r.killed ? 'answered, did not exit' : 'ran';
    return `| ${r.name} | ${r.file} | ${required.includes(r.name) ? 'yes' : 'no'} | ${r.ran ? outcome : 'DID NOT RUN'} | ${r.killed ? 'killed' : (r.code ?? 'killed')} | ${cell(r.stdout)} | ${r.ran ? '-' : cell(failure || r.stderr)} |`;
  });
  return [
    `## ${label} (${kind})`,
    '',
    `sha256 ${hash}${commit ? `, built from ${commit}` : ''}. Prompt: "${PROMPT}". "ran" is exit code 0 with some text; the text is not checked. "answered, did not exit" is a build that gave its text and then had to be killed.`,
    '',
    '| model | file | required | result | exit code | text | error |',
    '|---|---|---|---|---|---|---|',
    ...rows,
  ].join('\n') + '\n';
}

if (process.argv[1]?.endsWith('release-probe.mjs')) {
  const o = parseProbeArgs(process.argv.slice(2));
  const binary = KINDS[o.kind].binary(o.bin);
  const hash = await sha256(binary);
  const build = { label: o.label, kind: o.kind, hash, commit: sourceCommit(binary, hash), required: o.required };
  mkdirSync(o.dir, { recursive: true });
  const results = [];
  const probed = { ...o, flags: await runFlags(o) };
  for (const m of o.models) results.push(await probe(probed, m.name, await fetchModel(m, resolve(o.dir))));
  const report = toMarkdown(results, build);
  console.log(report);
  mkdirSync(o.out, { recursive: true });
  writeFileSync(join(o.out, 'probe.md'), report);
  writeFileSync(join(o.out, 'probe.json'), JSON.stringify({ ...build, prompt: PROMPT, results }, null, 2));
  const failed = results.filter((r) => !r.ran && o.required.includes(r.name));
  if (failed.length) {
    console.error(`${o.label} did not run: ${failed.map((r) => r.name).join(', ')}`);
    process.exit(1);
  }
}
