# Rounds of `bfi bench` on the 4B target with the 0.6B draft, with the whole machine's
# CPU load sampled every 5 s, before, during and after the rounds. Each round is the
# bench's own A/B: the plain decode and the drafted decode, back to back.
#
# Run from the repository root with BFI_BENCH_DIR set to a folder holding `models\`.
# The script writes its evidence itself, into
#   docs\bench\workload-2026-12-23\results\spec-phases-<target>-<draft>-<short HEAD>\
# as bfi-r1.txt .. bfi-rN.txt, load.txt and provenance.txt. The bench runs with
# BFI_BENCH_DIR as its working directory, so the logs name `models\...`, not a local path.
#
# The binary is built from `git archive HEAD` (a clean tree, its own target dir under
# BFI_BENCH_DIR\spec-phases-build), so uncommitted work in the checkout cannot reach it.
# provenance.txt records the commit, the binary's SHA-256, and what was left OUT of the
# build: the checkout's `git status --porcelain` and the SHA-256 of the raw
# `git diff HEAD` bytes (written with --output, hashed with Get-FileHash).
param([int]$Rounds = 3, [int]$IdleSeconds = 60)
$ErrorActionPreference = 'Continue'
$root = $env:BFI_BENCH_DIR
if (-not $root) { throw 'set BFI_BENCH_DIR' }
$repo = (Get-Location).Path
$target = 'Qwen3-4B-Q4_K_M'
$draft = 'Qwen3-0.6B-Q4_K_M'

$head = (git rev-parse HEAD).Trim()
$short = (git rev-parse --short HEAD).Trim()
$out = Join-Path $repo "docs\bench\workload-2026-12-23\results\spec-phases-$target-$draft-$short"
New-Item -ItemType Directory -Force $out | Out-Null

$build = Join-Path $root 'spec-phases-build'
$src = Join-Path $build 'src'
if (Test-Path $src) { Remove-Item -Recurse -Force $src }
New-Item -ItemType Directory -Force $src | Out-Null
$tar = Join-Path $build 'src.tar'
git archive --format=tar -o $tar HEAD
tar -xf $tar -C $src
Remove-Item $tar
$env:CARGO_TARGET_DIR = Join-Path $build 'target'
Push-Location $src
cargo build --release -p bfi
$built = $LASTEXITCODE
Pop-Location
if ($built -ne 0) { throw "cargo build failed ($built)" }
$bin = Join-Path $build 'bfi.exe'
Copy-Item (Join-Path $env:CARGO_TARGET_DIR 'release\bfi.exe') $bin -Force

$diffFile = Join-Path $build 'checkout.diff'
git diff HEAD --output=$diffFile
$status = git status --porcelain | Out-String
@(
    "built from: git archive $head (clean tree, cargo build --release -p bfi)"
    "bfi.exe sha256: $((Get-FileHash $bin -Algorithm SHA256).Hash.ToLower())"
    "git rev-parse HEAD: $head"
    "checkout git diff HEAD sha256 (raw bytes, not in the build): $((Get-FileHash $diffFile -Algorithm SHA256).Hash.ToLower())"
    "checkout git status --porcelain (not in the build):"
    $status.TrimEnd()
) | Set-Content (Join-Path $out 'provenance.txt')

$load = Join-Path $out 'load.txt'
if (Test-Path $load) { Remove-Item $load }
$sampler = Start-Job -ScriptBlock {
    param($file)
    while ($true) {
        $v = (Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 5 -MaxSamples 1).CounterSamples[0].CookedValue
        Add-Content $file ("{0:HH:mm:ss} {1:N1}" -f (Get-Date), $v)
    }
} -ArgumentList $load
Push-Location $root
# The machine with the benchmark stopped, before and after the rounds.
Add-Content $load "idle start $(Get-Date -Format HH:mm:ss)"
Start-Sleep -Seconds $IdleSeconds
for ($r = 1; $r -le $Rounds; $r++) {
    Add-Content $load "round $r start $(Get-Date -Format HH:mm:ss)"
    $log = Join-Path $out "bfi-r$r.txt"
    & $bin bench "models\$target.gguf" --pp 1 --tg 128 --draft-model "models\$draft.gguf" --draft-len 4 *> $log
    Add-Content $load "round $r done $(Get-Date -Format HH:mm:ss)"
}
Add-Content $load "idle start $(Get-Date -Format HH:mm:ss)"
Start-Sleep -Seconds $IdleSeconds
Add-Content $load "idle done $(Get-Date -Format HH:mm:ss)"
Pop-Location
Stop-Job $sampler; Remove-Job $sampler
"done" | Set-Content (Join-Path $build 'DONE')
