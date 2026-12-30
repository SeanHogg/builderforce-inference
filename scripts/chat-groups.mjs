// Throwaway CI experiment for BfiEngine CPU chat. No published build uses these hooks.
import assert from 'node:assert/strict';
import { appendFileSync, createReadStream, readFileSync, statSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { Readable } from 'node:stream';
import { fileURLToPath } from 'node:url';

const [mode, root, size, length] = process.argv.slice(2);
const targets = { '0.6B': 32 };
function edit(file, from, to) {
  const path = resolve(root, 'crates/bfi-engine/src', file);
  const src = readFileSync(path, 'utf8');
  assert.equal(src.split(from).length, 2, from);
  writeFileSync(path, src.replace(from, () => to));
}
function instrument() {
  // Both revisions time the same span and hash the entire final logit vector after timing it.
  edit('chat.rs', '    let (lead, last) = bfi_models::prompt_groups(prompt, group);', `    let (lead, last) = bfi_models::prompt_groups(prompt, group);
    let start = std::time::Instant::now();
    let mut calls = 0;`);
  const feed = size !== 'immediate' ? 'model.prefill(part, host).await?;' : 'model.prefill(part, prompt.len(), host).await?;';
  edit('chat.rs', feed, feed + '\n        calls += 1;');
  for (const indent of size === 'candidate' ? ['        '] : ['        ', '    ']) {
    const check = '\n' + indent + 'if stop() {\n' + indent + '    return Err(error(Kind::Aborted, ""));';
    edit('chat.rs', check, check.replace('return Err', 'eprintln!("ABORT_GROUP {} {}", group, ' + (size === 'candidate' ? 'fed / group' : 'calls') + ');\n' + indent + '    return Err'));
  }
  edit('chat.rs', '    model.logits(last, host).await\n', `    let logits = model.logits(last, host).await?;
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    assert!(!logits.is_empty() && logits.iter().all(|v| v.is_finite()));
    use bfi_runtime::digest::{digest_reader, DigestAlg};
    let bytes = bfi_gguf::le_bytes_of(&logits);
    let (hash, _) = digest_reader(&bytes[..], &DigestAlg::Sha256).unwrap();
    eprintln!("CHAT_PASS {} {} {} {} {}", group, calls + 1, prompt.len(), ms, hash);
    Ok(logits)
`);
}

async function sample() {
  const dir = resolve(root, 'crates/bfi-node');
  const { BfiEngine } = createRequire(import.meta.url)(dir).loadBfiNode(resolve(root, 'chat.node'));
  const model = resolve('model.gguf');
  const engine = await BfiEngine.create({ backend: 'cpu' });
  const started = performance.now();
  try {
    const stream = Readable.toWeb(createReadStream(model, { highWaterMark: 4 << 20 }));
    const info = await engine.load(stream, statSync(model).size, () => {}, { prefixCacheBudgetBytes: 0, kvBudgetBytes: (length === '2k' ? 512 : 256) << 20 });
    const load = performance.now() - started;
    const afterLoad = process.memoryUsage.rss() / (1 << 20);
    assert.equal(engine.backend, 'cpu');
    const request = repeats => JSON.stringify({
      stream: true, max_tokens: 16, temperature: 0,
      messages: [{ role: 'user', content: 'Answer Use the following facts to answer the question. ' +
        'A red box holds six green apples. '.repeat(repeats) + 'Count from one to fifty in English.' }],
    });
    const body = request(length === '2k' ? 253 : 55);
    if (mode === 'abort') {
      const abort = new AbortController();
      let issued;
      const timer = setTimeout(() => { issued = performance.now(); abort.abort(); }, 75);
      try {
        await assert.rejects(engine.chat(body, () => assert.fail('late abort'), abort.signal), /aborted/);
      } finally {
        clearTimeout(timer);
      }
      const abort_ms = performance.now() - issued;
      assert(abort_ms >= 0);
      return { abort_ms, abort_rss: process.resourceUsage().maxRSS / 1024 };
    }
    let first, last, chunks = 0;
    const text = [];
    const start = performance.now();
    const completion = JSON.parse(await engine.chat(body, line => {
      const delta = JSON.parse(line).choices?.[0]?.delta;
      const value = delta?.content || delta?.reasoning_content;
      if (!value) return;
      last = performance.now();
      first ??= last;
      chunks++;
      text.push([delta.reasoning_content ?? '', delta.content ?? '']);
    }, new AbortController().signal));
    const rss = process.resourceUsage().maxRSS / 1024;
    const afterChat = process.memoryUsage.rss() / (1 << 20);
    const tokens = completion.usage.prompt_tokens;
    assert(tokens === (length === '2k' ? 2050 : 466) && tokens + 16 <= info.contextTokens);
    assert.equal(completion.usage.completion_tokens, 16);
    assert.equal(completion.reusedPrefixTokens, 0);
    assert.equal(chunks, 16);
    assert(last > first);
    const output = createHash('sha256').update(JSON.stringify(text)).digest('hex');
    return { size, length, ctx: info.contextTokens, load, tokens, ttft: first - start,
      decode: (chunks - 1) * 1000 / (last - first), output, rss, afterLoad, afterChat };
  } finally { engine.dispose(); }
}

function collect() {
  const target = targets[size];
  assert(target);
  const rows = [];
  for (let round = 1; round <= 7; round++) for (const length of ['short','2k']) {
    const groups = ['base', 'immediate', 'candidate'];
    groups.push(...groups.splice(0, round % 3));
    if (round % 2 === 0) groups.reverse();
    for (const variant of groups) {
      const group = variant === 'base' ? 4 : target;
      const tree = '../' + variant;
      const result = spawnSync(process.execPath, [fileURLToPath(import.meta.url), 'sample', tree, size, length],
        { encoding: 'utf8', timeout: 420_000 });
      assert.equal(result.status, 0, String(result.error ?? result.stderr));
      const row = JSON.parse(result.stdout.trim());
      const data = result.stderr.match(/^CHAT_PASS (\d+) (\d+) (\d+) ([\d.]+) ([a-f0-9]{64})$/m);
      assert(data, result.stderr);
      assert.equal(+data[1], group);
      assert.equal(+data[2], Math.ceil(row.tokens / group));
      assert.equal(+data[3], row.tokens);
      const aborted = spawnSync(process.execPath, [fileURLToPath(import.meta.url), 'abort', tree, size, length],
        { encoding: 'utf8', timeout: 120_000 });
      assert.equal(aborted.status, 0, String(aborted.error ?? aborted.stderr));
      Object.assign(row, JSON.parse(aborted.stdout.trim()));
      assert.match(aborted.stderr, new RegExp('^ABORT_GROUP ' + group + ' [1-9][0-9]*$', 'm'));
      Object.assign(row, { variant, group, round, calls: +data[2], pp: row.tokens * 1000 / +data[4], logits: data[5] });
      console.log(JSON.stringify(row));
      appendFileSync(size + '.jsonl', JSON.stringify(row) + '\n');
      rows.push(row);
    }
  }
  return rows;
}

function report(rows) {
  const stats = (samples, key) => {
    const xs = samples.map(s => s[key]).sort((a,b) => a-b);
    assert.equal(xs.length, 7);
    assert(xs.every(n => Number.isFinite(n) && n > 0), key);
    return { min: xs[0], median: xs[3], max: xs[6] };
  };
  for (const length of ['short','2k']) {
    const group = rows.filter(r => r.length === length);
    assert.equal(group.length, 21);
    const control = group.filter(r => r.group === 4);
    const immediate = stats(group.filter(r => r.variant === 'immediate'), 'ttft');
    for (const variant of ['base', 'immediate', 'candidate']) {
      const samples = group.filter(r => r.variant === variant);
      const width = samples[0].group;
      const parity = samples.every(r => ['tokens', 'ctx', 'output', 'logits'].every(k => r[k] === control[0][k]));
      const metrics = samples => Object.fromEntries(['ttft', 'pp', 'decode', 'rss', 'load', 'abort_ms', 'abort_rss', 'afterLoad', 'afterChat'].map(k => [k, stats(samples, k)]));
      assert(parity, 'prompt logits or output differ');
      const a = metrics(control), b = metrics(samples);
      const safe = parity && b.ttft.median <= 1.03 * a.ttft.median && b.decode.median >= 0.97 * a.decode.median
        && b.rss.median <= a.rss.median + 32 && b.abort_ms.median <= Math.max(250, a.abort_ms.median)
        && b.abort_ms.max <= Math.max(500, a.abort_ms.max) && b.abort_rss.median <= a.abort_rss.median + 32
        && (variant !== 'candidate' || b.ttft.median <= 1.05 * immediate.median);
      console.log('RESULT', JSON.stringify({ size, length, variant, width, adaptive: variant === 'candidate', tokens: samples[0].tokens,
        calls: samples[0].calls, parity, safe, win: b.ttft.median <= a.ttft.median * 0.90,
        separate: b.ttft.max < a.ttft.min, ...b }));
    }
  }
}

if (mode === 'instrument') instrument();
else if (mode === 'sample' || mode === 'abort') { console.log(JSON.stringify(await sample())); }
else if (mode === 'collect') report(collect());
else throw Error('unknown mode');
