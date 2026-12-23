# Rounds of `bfi bench` on the 4B target with the 0.6B draft, with the whole machine's
# CPU load sampled every 5 s, before, during and after the rounds. Set BFI_BENCH_DIR to a
# folder with `models\`; results go to $BFI_BENCH_DIR\spec-phases. Run from the
# repository root.
#
# The binary is built from `git archive HEAD` (a clean tree, its own target dir), so
# uncommitted work in the checkout cannot reach it. provenance.txt records the commit,
# the binary's SHA-256, and the checkout's `git status --porcelain` and `git diff HEAD`
# hash: what was left OUT of the build.
param([int]$Rounds = 3, [int]$IdleSeconds = 60)
$ErrorActionPreference = 'Continue'
$root = $env:BFI_BENCH_DIR
if (-not $root) { throw 'set BFI_BENCH_DIR' }
$dir = Join-Path $root 'spec-phases'
New-Item -ItemType Directory -Force $dir | Out-Null

$head = (git rev-parse HEAD).Trim()
$src = Join-Path $dir 'src'
if (Test-Path $src) { Remove-Item -Recurse -Force $src }
New-Item -ItemType Directory -Force $src | Out-Null
$tar = Join-Path $dir 'src.tar'
git archive --format=tar -o $tar HEAD
tar -xf $tar -C $src
Remove-Item $tar
$env:CARGO_TARGET_DIR = Join-Path $dir 'target'
Push-Location $src
cargo build --release -p bfi
$built = $LASTEXITCODE
Pop-Location
if ($built -ne 0) { throw "cargo build failed ($built)" }
$bin = Join-Path $dir 'bfi.exe'
Copy-Item (Join-Path $env:CARGO_TARGET_DIR 'release\bfi.exe') $bin -Force

$diff = git diff HEAD | Out-String
$diffHash = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($diff))).Replace('-', '').ToLower()
$status = git status --porcelain | Out-String
@(
    "built from: git archive $head (clean tree, cargo build --release -p bfi)"
    "bfi.exe sha256: $((Get-FileHash $bin -Algorithm SHA256).Hash.ToLower())"
    "git rev-parse HEAD: $head"
    "checkout git diff HEAD sha256 (not in the build): $diffHash"
    "checkout git status --porcelain (not in the build):"
    $status.TrimEnd()
) | Set-Content (Join-Path $dir 'provenance.txt')

$models = Join-Path $root 'models'
$load = Join-Path $dir 'load.txt'
if (Test-Path $load) { Remove-Item $load }
$sampler = Start-Job -ScriptBlock {
    param($out)
    while ($true) {
        $v = (Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 5 -MaxSamples 1).CounterSamples[0].CookedValue
        Add-Content $out ("{0:HH:mm:ss} {1:N1}" -f (Get-Date), $v)
    }
} -ArgumentList $load
# The machine with the benchmark stopped, before and after the rounds.
Add-Content $load "idle start $(Get-Date -Format HH:mm:ss)"
Start-Sleep -Seconds $IdleSeconds
for ($r = 1; $r -le $Rounds; $r++) {
    Add-Content $load "round $r start $(Get-Date -Format HH:mm:ss)"
    $log = Join-Path $dir "round$r.txt"
    & $bin bench (Join-Path $models 'Qwen3-4B-Q4_K_M.gguf') --pp 1 --tg 128 --draft-model (Join-Path $models 'Qwen3-0.6B-Q4_K_M.gguf') --draft-len 4 *> $log
    Add-Content $load "round $r done $(Get-Date -Format HH:mm:ss)"
}
Add-Content $load "idle start $(Get-Date -Format HH:mm:ss)"
Start-Sleep -Seconds $IdleSeconds
Add-Content $load "idle done $(Get-Date -Format HH:mm:ss)"
Stop-Job $sampler; Remove-Job $sampler
"done" | Set-Content (Join-Path $dir 'DONE')
