// every metadata key of a GGUF, whole header (sequential range requests): node hdr3.mjs url
const url = process.argv[2]; let b = Buffer.alloc(0), p = 0;
const need = async (n) => { while (p + n > b.length) { const from = b.length, to = from + (1 << 20) - 1; for (let i = 0; ; i++) { try { const r = await fetch(url, { headers: { range: `bytes=${from}-${to}` }, signal: AbortSignal.timeout(45000) }); if (r.status !== 206) throw new Error(r.status); b = Buffer.concat([b, Buffer.from(await r.arrayBuffer())]); break; } catch (e) { if (i > 5) throw e; } } } };
const u32 = async () => { await need(4); p += 4; return b.readUInt32LE(p - 4); }, u64 = async () => { await need(8); p += 8; return Number(b.readBigUInt64LE(p - 8)); };
const str = async () => { const n = await u64(); await need(n); p += n; return b.toString('utf8', p - n, p); };
const z = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];
const val = async (t) => { if (t === 8) return str(); if (t === 9) { const e = await u32(), n = await u64(); for (let i = 0; i < n; i++) await val(e); return `[${n}]`; } if (t === 4) return u32(); await need(z[t]); p += z[t]; return t === 7 ? !!b[p - 1] : `type ${t}`; };
p = 16; const n = await u64(); for (let i = 0; i < n; i++) { const k = await str(), t = await u32(), v = await val(t); console.log(k, '=', String(v).slice(0, 80).replace(/\n/g, '\\n')); }
