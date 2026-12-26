// Bench-only: held memory (RSS) as residentBytes, and the peak since a prompt began on stderr.
import { readFileSync, writeFileSync } from "node:fs";
const root = process.argv[2];
const edit = (f, a, b) => {
  const s = readFileSync(root + f, "utf8");
  if (s.split(a).length !== 2) throw new Error(f + ": " + a);
  writeFileSync(root + f, s.replace(a, () => b));
};
edit("/crates/bfi-runtime/src/serve_metrics.rs", "resident_bytes: engine.weight_bytes() + engine.prefix_cache_bytes() as u64", `resident_bytes: {
                let s = std::fs::read_to_string("/proc/self/status").unwrap();
                let kb = |k: &str| s.lines().find(|l| l.starts_with(k)).unwrap().split_whitespace().nth(1).unwrap().parse::<u64>().unwrap();
                eprintln!("prompt_peak_kb {}", kb("VmHWM:"));
                kb("VmRSS:") * 1024
            }`);
edit("/crates/bfi-runtime/src/engine/prefill.rs", "        let prompt_len = ids.len();\n", `        let prompt_len = ids.len();
        if prompt_len >= 256 {
            std::fs::write("/proc/self/clear_refs", "5").unwrap();
        }
`);
