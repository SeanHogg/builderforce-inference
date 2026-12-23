# Rounds of `bfi bench` on the 4B target with the 0.6B draft, with the whole machine's
# CPU load sampled every 5 s. Set BFI_BENCH_DIR to a folder with `models\`; results go to
# $BFI_BENCH_DIR\spec-phases. Run from the repository root after `cargo build --release -p bfi`.
param([int]$Rounds = 3)
$ErrorActionPreference = 'Continue'
$root = $env:BFI_BENCH_DIR
if (-not $root) { throw 'set BFI_BENCH_DIR' }
$dir = Join-Path $root 'spec-phases'
New-Item -ItemType Directory -Force $dir | Out-Null
$bin = Join-Path $dir 'bfi.exe'
Copy-Item 'target\release\bfi.exe' $bin -Force # a rebuild during the run cannot change the binary
$models = Join-Path $root 'models'
$load = Join-Path $dir 'load.txt'
$sampler = Start-Job -ScriptBlock {
    param($out)
    while ($true) {
        $v = (Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 5 -MaxSamples 1).CounterSamples[0].CookedValue
        Add-Content $out ("{0:HH:mm:ss} {1:N1}" -f (Get-Date), $v)
    }
} -ArgumentList $load
for ($r = 1; $r -le $Rounds; $r++) {
    $log = Join-Path $dir "round$r.txt"
    & $bin bench (Join-Path $models 'Qwen3-4B-Q4_K_M.gguf') --pp 1 --tg 128 --draft-model (Join-Path $models 'Qwen3-0.6B-Q4_K_M.gguf') --draft-len 4 *> $log
    Add-Content $load "round $r done $(Get-Date -Format HH:mm:ss)"
}
Stop-Job $sampler; Remove-Job $sampler
"done" | Set-Content (Join-Path $dir 'DONE')
