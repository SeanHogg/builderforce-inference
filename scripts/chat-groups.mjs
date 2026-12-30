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
const targets = { '0.6B': 32, '1.7B': 16, '4B': 8 };
function edit(file, from, to) {
  const path = resolve(root, 'crates/bfi-engine/src', file);
  const src = readFileSync(path, 'utf8');
  assert.equal(src.split(from).length, 2, from);
  writeFileSync(path, src.replace(from, () => to));
}
function instrument() {
  // Both revisions time the same span and hash the entire final logit vector after timing it.
  edit('chat.rs', '    let group = model.prefill_group();', `    let group = model.prefill_group();
    let start = std::time::Instant::now();
    let mut calls = 0;`);
  edit('chat.rs', '        model.prefill(part, host).await?;', '        model.prefill(part, host).await?;\n        calls += 1;');
  for (const indent of ['        ', '    ']) {
    const check = '\n' + indent + 'if stop() {\n' + indent + '    return Err(error(Kind::Aborted, ""));';
    edit('chat.rs', check, check.replace('return Err', 'eprintln!("ABORT_GROUP {} {}", group, calls);\n' + indent + '    return Err'));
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
  if (size === 'candidate') {
    // Override only the size tier. The memory and eligibility checks still run.
    edit('load_host/groups.rs', '    match params {', `    if let Ok(group) = std::env::var("BENCH_GROUP") {
        return group.parse().unwrap();
    }
    match params {`);
  }
}

async function sample() {
  const dir = resolve(root, 'crates/bfi-node');
  const { BfiEngine } = createRequire(import.meta.url)(dir).loadBfiNode(resolve(root, 'chat.node'));
  const model = resolve('model.gguf');
  const engine = await BfiEngine.create({ backend: 'cpu' });
  const started = performance.now();
  try {
    const stream = Readable.toWeb(createReadStream(model, { highWaterMark: 4 << 20 }));
    const info = await engine.load(stream, statSync(model).size, () => {}, { prefixCacheBudgetBytes: 0, kvBudgetBytes: 256 << 20 });
    const load = performance.now() - started;
    assert.equal(engine.backend, 'cpu');
    const request = repeats => JSON.stringify({
      stream: true, max_tokens: 16, temperature: 0,
      messages: [{ role: 'user', content: 'Answer Use the following facts to answer the question. ' +
        'A red box holds six green apples. '.repeat(repeats) + 'Count from one to fifty in English.' }],
    });
    const body = request(length === 'short' ? 12 : 55);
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
    const tokens = completion.usage.prompt_tokens;
    assert.equal(completion.usage.completion_tokens, 16);
    assert.equal(completion.reusedPrefixTokens, 0);
    assert.equal(chunks, 16);
    assert(last > first);
    const output = createHash('sha256').update(JSON.stringify(text)).digest('hex');
    const abort = new AbortController();
    let issued;
    const timer = setTimeout(() => { issued = performance.now(); abort.abort(); }, 75);
    try {
      await assert.rejects(engine.chat(request(80), () => assert.fail('late abort'), abort.signal), /aborted/);
    } finally {
      clearTimeout(timer);
    }
    const abort_ms = performance.now() - issued;
    assert(abort_ms >= 0);
    return { size, length, ctx: info.contextTokens, load, tokens, ttft: first - start,
      decode: (chunks - 1) * 1000 / (last - first), output, rss, abort_ms };
  } finally { engine.dispose(); }
}

function collect() {
  const target = targets[size];
  assert(target);
  const rows = [];
  for (let round = 1; round <= 7; round++) for (const length of ['short', 'long']) {
    const groups = [4, 8, 16, 32];
    if (round % 2 === 0) groups.reverse();
    for (const group of groups) {
      const env = { ...process.env };
      delete env.BENCH_GROUP;
      if (group !== 4 && group !== target) env.BENCH_GROUP = String(group);
      const tree = group === 4 ? '../base' : '../candidate';
      const result = spawnSync(process.execPath, [fileURLToPath(import.meta.url), 'sample', tree, size, length],
        { env, encoding: 'utf8', timeout: 180_000 });
      assert.equal(result.status, 0, String(result.error ?? result.stderr));
      const row = JSON.parse(result.stdout.trim());
      const data = result.stderr.match(/^CHAT_PASS (\d+) (\d+) (\d+) ([\d.]+) ([a-f0-9]{64})$/m);
      assert(data, result.stderr);
      assert.equal(+data[1], group);
      assert.equal(+data[2], Math.ceil(row.tokens / group));
      assert.equal(+data[3], row.tokens);
      assert.match(result.stderr, new RegExp('^ABORT_GROUP ' + group + ' [1-9][0-9]*$', 'm'));
      Object.assign(row, { group, round, calls: +data[2], pp: row.tokens * 1000 / +data[4], logits: data[5] });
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
  for (const length of ['short', 'long']) {
    const group = rows.filter(r => r.length === length);
    assert.equal(group.length, 28);
    const control = group.filter(r => r.group === 4);
    for (const width of [4, 8, 16, 32]) {
      const samples = group.filter(r => r.group === width);
      const parity = samples.every(r => ['tokens', 'ctx', 'output', 'logits'].every(k => r[k] === control[0][k]));
      const metrics = samples => Object.fromEntries(['ttft', 'pp', 'decode', 'rss', 'load', 'abort_ms'].map(k => [k, stats(samples, k)]));
      const a = metrics(control), b = metrics(samples);
      const safe = parity && b.ttft.median <= 1.03 * a.ttft.median && b.decode.median >= 0.97 * a.decode.median
        && b.rss.median <= a.rss.median + 32 && b.abort_ms.median <= Math.max(250, a.abort_ms.median)
        && b.abort_ms.max <= Math.max(500, a.abort_ms.max);
      console.log('RESULT', JSON.stringify({ size, length, width, adaptive: width === targets[size], tokens: samples[0].tokens,
        calls: samples[0].calls, parity, safe, win: b.ttft.median <= a.ttft.median * 0.90,
        separate: b.ttft.max < a.ttft.min, ...b }));
    }
  }
}

if (mode === 'instrument') instrument();
else if (mode === 'sample') { console.log(JSON.stringify(await sample())); }
else if (mode === 'collect') report(collect());
else throw Error('unknown mode');
