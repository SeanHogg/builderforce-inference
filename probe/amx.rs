//! Throwaway: each part of an AMX prefill matmul on its own, in cycles of the clock the core holds
//! right after AMX work. One thread per argument count.
use std::arch::{asm, x86_64::*};
use std::time::{Duration, Instant};
const NB: usize = 32; // q8 blocks of 32 weights: n_in = 1024
const KB: usize = 4; // k blocks of 256
const AS: usize = NB * 36;
const KS: usize = KB * 292;
const KG: usize = 640 + 8192; // scales and offsets, then two planes
const Q8G: usize = NB * 576;
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct C([[i32; 16]; 16]);
fn permitted() -> bool {
    let r: i64;
    unsafe { asm!("syscall", inlateout("rax") 158i64 => r, in("rdi") 0x1023, in("rsi") 18, lateout("rcx") _, lateout("r11") _) };
    r == 0
}
#[repr(C, align(64))]
struct Cfg { p: u8, s: u8, r: [u8; 14], colsb: [u16; 16], rows: [u8; 16] }
unsafe fn cfg(acts: &[usize], weights: &[usize], steps: usize) {
    let mut c = Cfg { p: 1, s: 0, r: [0; 14], colsb: [0; 16], rows: [0; 16] };
    for i in 0..8 { c.colsb[i] = 64; c.rows[i] = 16; }
    for &i in acts { c.colsb[i] = 4 * steps as u16; }
    for &i in weights { c.rows[i] = steps as u8; }
    asm!("ldtilecfg [{}]", in(reg) &c);
}
macro_rules! tile { ($($t:tt)*) => { asm!($($t)*, out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _, out("tmm4") _, out("tmm5") _, out("tmm6") _, out("tmm7") _, options(nostack)) } }
macro_rules! q8_product { ($name:ident, $c:literal, $a:literal, $w:literal) => {
    #[inline(always)]
    unsafe fn $name(a: *const u8, w: *const u8, o: *mut C) {
        tile!(concat!("tilezero ", $c), concat!("tileloadd ", $a, ", [{a} + {s}*1]"), concat!("tileloadd ", $w, ", [{w} + {r}*1]"),
            concat!("tdpbssd ", $c, ", ", $a, ", ", $w), concat!("tilestored [{o} + {r}*1], ", $c),
            a = in(reg) a, s = in(reg) AS, w = in(reg) w, r = in(reg) 64usize, o = in(reg) o)
    }
} }
q8_product!(p0, "tmm0", "tmm2", "tmm3");
q8_product!(p1, "tmm1", "tmm4", "tmm5");
/// Two blocks at once: four accumulators taking turns.
#[inline(always)]
unsafe fn k4(a: [*const u8; 2], g: [*const u8; 2], o: *mut [C; 2], o1: *mut [C; 2]) {
    macro_rules! st { ($x:literal, $w:literal) => { concat!(
        "tileloadd tmm4, [{a0} + {s}*1 + ", $x, "]\ntileloadd tmm6, [{g0} + {r}*1 + ", $w, "]\ntdpbssd tmm0, tmm4, tmm6\n",
        "tileloadd tmm5, [{a1} + {s}*1 + ", $x, "]\ntileloadd tmm7, [{g1} + {r}*1 + ", $w, "]\ntdpbssd tmm2, tmm5, tmm7\n",
        "tileloadd tmm6, [{g0} + {r}*1 + 4096 + ", $w, "]\ntdpbssd tmm1, tmm4, tmm6\n",
        "tileloadd tmm7, [{g1} + {r}*1 + 4096 + ", $w, "]\ntdpbssd tmm3, tmm5, tmm7\n") } }
    tile!("tilezero tmm0", "tilezero tmm1", "tilezero tmm2", "tilezero tmm3", st!("0", "0"), st!("64", "1024"), st!("128", "2048"), st!("192", "3072"),
        "tilestored [{o} + {r}*1], tmm0", "tilestored [{o} + {r}*1 + 1024], tmm1", "tilestored [{o1} + {r}*1], tmm2", "tilestored [{o1} + {r}*1 + 1024], tmm3",
        a0 = in(reg) a[0], a1 = in(reg) a[1], g0 = in(reg) g[0], g1 = in(reg) g[1], s = in(reg) KS, r = in(reg) 64usize, o = in(reg) o, o1 = in(reg) o1)
}
/// The branch's product: one block, two accumulators.
#[inline(always)]
unsafe fn k2(a: *const u8, g: *const u8, o: *mut [C; 2]) {
    macro_rules! st { ($x:literal, $w:literal) => { concat!("tileloadd tmm2, [{a} + {s}*1 + ", $x, "]\ntileloadd tmm3, [{g} + {r}*1 + ", $w, "]\ntdpbssd tmm0, tmm2, tmm3\ntileloadd tmm3, [{g} + {r}*1 + 4096 + ", $w, "]\ntdpbssd tmm1, tmm2, tmm3\n") } }
    tile!("tilezero tmm0", "tilezero tmm1", st!("0", "0"), st!("64", "1024"), st!("128", "2048"), st!("192", "3072"),
        "tilestored [{o} + {r}*1], tmm0", "tilestored [{o} + {r}*1 + 1024], tmm1", a = in(reg) a, g = in(reg) g, s = in(reg) KS, r = in(reg) 64usize, o = in(reg) o)
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512dq,fma")]
unsafe fn fold8(acc: &mut [__m512; 16], d: *const u8, y: *const u8, s: &C) {
    let d = _mm512_loadu_ps(d.cast());
    for t in 0..16 {
        let k = _mm512_mul_ps(d, _mm512_set1_ps(*y.add(t * AS).cast::<f32>()));
        acc[t] = _mm512_fmadd_ps(k, _mm512_cvtepi32_ps(_mm512_load_si512(s.0[t].as_ptr().cast())), acc[t]);
    }
}
#[derive(Clone, Copy)]
struct Do { mode: usize, cfg: bool, tiles: bool, folds: bool }
/// mode 0: one tile set, a block ahead (the branch); 1: two sets; 2: two sets, two ahead.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512dq,fma")]
unsafe fn q8(g: *const u8, x: *const u8, out: &mut [[f32; 16]; 16], v: Do, sums: &mut [C; 4]) {
    if v.cfg { cfg(&[2, 4], &[3, 5], 8); }
    let mut acc = [_mm512_setzero_ps(); 16];
    let ahead = if v.mode == 2 { 2 } else { 1 };
    let sp = sums.as_mut_ptr();
    let tile = |b: usize| if v.tiles && b < NB {
        let (a, w, o) = (x.add(b * 36 + 4), g.add(b * 576 + 64), sp.add(b % 4));
        if v.mode > 0 && b % 2 == 1 { p1(a, w, o) } else { p0(a, w, o) }
    };
    for b in 0..ahead { tile(b); }
    for b in 0..NB {
        tile(b + ahead);
        if v.folds { fold8(&mut acc, g.add(b * 576), x.add(b * 36), &*sp.add(b % 4)); }
    }
    if v.cfg { asm!("tilerelease"); }
    for t in 0..16 { _mm512_storeu_ps(out[t].as_mut_ptr(), acc[t]); }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512dq,fma")]
unsafe fn foldk(acc: &mut [[__m512d; 2]; 16], g: *const u8, y: *const u8, s: &[C; 2]) {
    let w = |p: *const u8| { let v = _mm512_loadu_ps(p.cast()); [_mm512_cvtps_pd(_mm512_castps512_ps256(v)), _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(v))] };
    let i = |v: __m512i| [_mm512_cvtepi32_pd(_mm512_castsi512_si256(v)), _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64::<1>(v))];
    let (d, m) = (w(g), w(g.add(64)));
    for t in 0..16 {
        let y = y.add(t * KS);
        let sum = _mm512_add_epi32(_mm512_slli_epi32::<6>(_mm512_load_si512(s[0].0[t].as_ptr().cast())), _mm512_load_si512(s[1].0[t].as_ptr().cast()));
        let mut o = _mm512_setzero_si512();
        for p in 0..8 { o = _mm512_dpwssd_epi32(o, _mm512_loadu_si512(g.add(128 + 64 * p).cast()), _mm512_set1_epi32(*y.add(260 + 4 * p).cast::<i32>())); }
        let dy = _mm512_set1_pd(*y.cast::<f32>() as f64);
        let (a, b) = (i(sum), i(o));
        for h in 0..2 { acc[t][h] = _mm512_fmadd_pd(_mm512_mul_pd(d[h], dy), a[h], acc[t][h]); acc[t][h] = _mm512_fmadd_pd(_mm512_mul_pd(m[h], dy), b[h], acc[t][h]); }
    }
}
/// mode 0: two accumulators, a block ahead (the branch); 1: four accumulators, two blocks at once.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512dq,fma")]
unsafe fn k(g: *const u8, x: *const u8, out: &mut [[f32; 16]; 16], v: Do, sums: &mut [[C; 2]; 4]) {
    if v.cfg { cfg(&[], &[], 16); }
    let mut acc = [[_mm512_setzero_pd(); 2]; 16];
    let sp = sums.as_mut_ptr();
    let (a, w) = (|b: usize| x.add(b * 292 + 4), |b: usize| g.add(b * KG + 640));
    if v.mode == 0 {
        let tile = |b: usize| if v.tiles && b < KB { k2(a(b), w(b), sp.add(b % 4)) };
        tile(0);
        for b in 0..KB { tile(b + 1); if v.folds { foldk(&mut acc, g.add(b * KG), x.add(b * 292), &*sp.add(b % 4)); } }
    } else {
        let tile = |b: usize| if v.tiles && b < KB { k4([a(b), a(b + 1)], [w(b), w(b + 1)], sp.add(b % 4), sp.add(b % 4 + 1)) };
        tile(0);
        for b in (0..KB).step_by(2) { tile(b + 2); if v.folds { for b in b..b + 2 { foldk(&mut acc, g.add(b * KG), x.add(b * 292), &*sp.add(b % 4)); } } }
    }
    if v.cfg { asm!("tilerelease"); }
    for t in 0..16 { _mm256_storeu_ps(out[t].as_mut_ptr(), _mm512_cvtpd_ps(acc[t][0])); _mm256_storeu_ps(out[t].as_mut_ptr().add(8), _mm512_cvtpd_ps(acc[t][1])); }
}
/// GHz of this core now: a chain of dependent adds, about 10 µs of it.
fn ghz() -> f64 {
    let t = Instant::now();
    unsafe { asm!("2:", "add {x}, 1", "add {x}, 1", "add {x}, 1", "add {x}, 1", "add {x}, 1", "add {x}, 1", "add {x}, 1", "add {x}, 1", "dec {n}", "jnz 2b", x = inout(reg) 0u64 => _, n = inout(reg) 4_000u64 => _) };
    32_000.0 / t.elapsed().as_nanos() as f64
}
fn mid(v: &mut [f64]) -> f64 { v.sort_by(f64::total_cmp); v[v.len() / 2] }
/// (median ns per call, median GHz read right after each sample) over 15 samples of about 3 ms.
fn time(mut f: impl FnMut()) -> (f64, f64) {
    let t = Instant::now();
    let mut calls = 0;
    while t.elapsed() < Duration::from_millis(3) { f(); calls += 1; }
    let (mut ns, mut hz) = (vec![], vec![]);
    for _ in 0..15 {
        let t = Instant::now();
        for _ in 0..calls { f(); }
        ns.push(t.elapsed().as_nanos() as f64 / calls as f64);
        hz.push(ghz());
    }
    (mid(&mut ns), mid(&mut hz))
}
/// 64-byte aligned copy space.
fn space(n: usize, seed: usize) -> &'static mut [u8] {
    let v = vec![0u8; n + 64].leak();
    let at = v.as_ptr().align_offset(64);
    let v = &mut v[at..at + n];
    for (i, b) in v.iter_mut().enumerate() { *b = ((i + seed) * 73 % 101) as u8; }
    v
}
fn run(who: usize, n: usize, gate: &std::sync::Barrier) {
    let say = |what: &str, (ns, f): (f64, f64), per: f64, macs: f64| if who == 0 { println!("RES {n}T | {what} | {:.0} ns | {f:.2} GHz | {:.1} cycles a unit | {:.0} GMAC/s |", ns, ns * f / per, macs / ns) };
    let go = |f: &mut dyn FnMut()| { gate.wait(); time(f) };
    let fl = |b: &mut [u8], at: usize| b[at..at + 4].copy_from_slice(&0.01f32.to_le_bytes());
    // 32 groups and 32 token tiles: one of each is in L1, all of them in L2 (q8: 590 + 590 KB).
    const G: usize = 32;
    let (g8, x8) = (space(G * Q8G, 1), space(G * 16 * AS, 2));
    let (gk, xk) = (space(G * KB * KG, 3), space(G * 16 * KS, 4));
    for i in 0..G * NB { for r in 0..16 { fl(g8, i * 576 + 4 * r); } }
    for i in (0..G * 16 * AS).step_by(36) { fl(x8, i); }
    for i in 0..G * KB { for r in 0..32 { fl(gk, i * KG + 4 * r); } }
    for i in (0..G * 16 * KS).step_by(292) { fl(xk, i); }
    say("clock with no AMX or AVX-512", go(&mut || { std::hint::black_box(ghz()); }), 1.0, 0.0);
    unsafe {
        cfg(&[], &[], 16);
        let (p, r) = (gk.as_ptr(), 64usize);
        say("tdpbssd, registers, one accumulator", go(&mut || tile!("tdpbssd tmm0, tmm6, tmm7", "tdpbssd tmm0, tmm6, tmm7", "tdpbssd tmm0, tmm6, tmm7", "tdpbssd tmm0, tmm6, tmm7")), 4.0, 65536.0);
        say("tdpbssd, registers, two accumulators", go(&mut || tile!("tdpbssd tmm0, tmm6, tmm7", "tdpbssd tmm1, tmm6, tmm7", "tdpbssd tmm0, tmm6, tmm7", "tdpbssd tmm1, tmm6, tmm7")), 4.0, 65536.0);
        say("tdpbssd, registers, four accumulators", go(&mut || tile!("tdpbssd tmm0, tmm6, tmm7", "tdpbssd tmm1, tmm6, tmm7", "tdpbssd tmm2, tmm6, tmm7", "tdpbssd tmm3, tmm6, tmm7")), 4.0, 65536.0);
        say("tileloadd, L1", go(&mut || tile!("tileloadd tmm0, [{p}+{r}*1]", "tileloadd tmm1, [{p}+{r}*1+1024]", "tileloadd tmm2, [{p}+{r}*1+2048]", "tileloadd tmm3, [{p}+{r}*1+3072]", p = in(reg) p, r = in(reg) r)), 4.0, 0.0);
        let mut at = 0;
        say("tileloadd, L2", go(&mut || { at = (at + 4096) % (G * KB * KG - 4096); tile!("tileloadd tmm0, [{p}+{r}*1]", "tileloadd tmm1, [{p}+{r}*1+1024]", "tileloadd tmm2, [{p}+{r}*1+2048]", "tileloadd tmm3, [{p}+{r}*1+3072]", p = in(reg) p.add(at / 64 * 64), r = in(reg) r) }), 4.0, 0.0);
        let ps = xk.as_ptr();
        say("tileloadd, L1, 1168 bytes apart and unaligned", go(&mut || tile!("tileloadd tmm0, [{p}+{r}*1+4]", "tileloadd tmm1, [{p}+{r}*1+68]", "tileloadd tmm2, [{p}+{r}*1+132]", "tileloadd tmm3, [{p}+{r}*1+196]", p = in(reg) ps, r = in(reg) KS)), 4.0, 0.0);
        let mut c = [C([[0; 16]; 16]); 4];
        let o = c.as_mut_ptr();
        say("tilestored, L1", go(&mut || tile!("tilestored [{p}+{r}*1], tmm0", "tilestored [{p}+{r}*1+1024], tmm1", "tilestored [{p}+{r}*1+2048], tmm2", "tilestored [{p}+{r}*1+3072], tmm3", p = in(reg) o, r = in(reg) r)), 4.0, 0.0);
        say("zero, load, load, tdpbssd: same three tiles each time", go(&mut || for _ in 0..2 { tile!("tilezero tmm0", "tileloadd tmm2, [{p}+{r}*1]", "tileloadd tmm3, [{p}+{r}*1+1024]", "tdpbssd tmm0, tmm2, tmm3", p = in(reg) p, r = in(reg) r) }), 2.0, 32768.0);
        say("the same, two sets of tiles taking turns", go(&mut || tile!("tilezero tmm0", "tileloadd tmm2, [{p}+{r}*1]", "tileloadd tmm3, [{p}+{r}*1+1024]", "tdpbssd tmm0, tmm2, tmm3", "tilezero tmm1", "tileloadd tmm4, [{p}+{r}*1]", "tileloadd tmm5, [{p}+{r}*1+1024]", "tdpbssd tmm1, tmm4, tmm5", p = in(reg) p, r = in(reg) r)), 2.0, 32768.0);
        asm!("tilerelease");
        say("ldtilecfg and tilerelease", go(&mut || { cfg(&[], &[], 16); asm!("tilerelease") }), 1.0, 0.0);
    }
    let macs = (16 * 16 * 1024) as f64;
    let d = |mode, cfg, tiles, folds| Do { mode, cfg, tiles, folds };
    let mut out = [[0.0f32; 16]; 16];
    let mut s8 = [C([[1; 16]; 16]); 4];
    let mut want = None;
    for (what, v) in [("q8 L1: as on the branch", d(0, true, true, true)), ("q8 L1: two tile sets", d(1, true, true, true)), ("q8 L1: two sets, two ahead", d(2, true, true, true)),
        ("q8 L1: products, loads and stores only, one set", d(0, true, true, false)), ("q8 L1: products, loads and stores only, two sets", d(1, true, true, false)), ("q8 L1: folds only", d(0, false, false, true))] {
        let t = go(&mut || unsafe { q8(g8.as_ptr(), x8.as_ptr(), &mut out, v, &mut s8) });
        if v.tiles && v.folds { assert_eq!(*want.get_or_insert(out), out, "{what}"); }
        say(what, t, NB as f64, macs);
    }
    for (what, mode) in [("q8 L2, one group over every token tile: as on the branch", 0), ("q8 L2: two sets, two ahead", 2)] {
        let mut i = 0;
        say(what, go(&mut || { i += 1; unsafe { q8(g8.as_ptr().add(i / G % G * Q8G), x8.as_ptr().add(i % G * 16 * AS), &mut out, d(mode, true, true, true), &mut s8) } }), NB as f64, macs);
    }
    let mut sk = [[C([[1; 16]; 16]); 2]; 4];
    let mut want = None;
    for (what, v) in [("k L1: as on the branch", d(0, true, true, true)), ("k L1: four accumulators", d(1, true, true, true)), ("k L1: products, loads and stores only, two accumulators", d(0, true, true, false)),
        ("k L1: products, loads and stores only, four accumulators", d(1, true, true, false)), ("k L1: folds only", d(0, false, false, true))] {
        let t = go(&mut || unsafe { k(gk.as_ptr(), xk.as_ptr(), &mut out, v, &mut sk) });
        if v.tiles && v.folds { assert_eq!(*want.get_or_insert(out), out, "{what}"); }
        say(what, t, KB as f64, macs);
    }
    for (what, mode) in [("k L2, one group over every token tile: as on the branch", 0), ("k L2: four accumulators", 1)] {
        let mut i = 0;
        say(what, go(&mut || { i += 1; unsafe { k(gk.as_ptr().add(i / G % G * KB * KG), xk.as_ptr().add(i % G * 16 * KS), &mut out, d(mode, true, true, true), &mut sk) } }), KB as f64, macs);
    }
}
fn main() {
    if !is_x86_feature_detected!("avx512vnni") || !permitted() { println!("RES no AMX here"); return; }
    let n: usize = std::env::args().nth(1).map_or(1, |a| a.parse().unwrap());
    let gate = std::sync::Barrier::new(n);
    std::thread::scope(|s| for who in 0..n { let gate = &gate; s.spawn(move || run(who, n, gate)); });
}
