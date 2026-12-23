# One round of the speculative-decoding benchmark: target + draft, the same three chat
# prompts, greedy, 128 tokens, decode tok/s with and without the draft. 8 threads.
param([int]$Round, [string]$Target = 'Qwen3-4B-Q4_K_M', [string]$Draft = 'Qwen3-0.6B-Q4_K_M', [int]$N = 128, [int]$K = 4)
$ErrorActionPreference = 'Stop'
$w = Split-Path -Parent $PSScriptRoot  # the bench folder: scripts/ and results/
$b = $env:BFI_BENCH_DIR  # holds models\, llamacpp\ (b13628) and ik\ (4b410dc) builds
$tg = "$b\models\$Target.gguf"; $dg = "$b\models\$Draft.gguf"
$out = "$w\results\spec-$Target-$Draft"
New-Item -ItemType Directory -Force $out | Out-Null
$bfi = if ($env:BFI_EXE) { $env:BFI_EXE } else { Join-Path $w "..\..\..\target\release\bfi.exe" }
$servers = @{ llamacpp = "$b\llamacpp\llama-server.exe"; ik = "$b\ik\src\build\bin\llama-server.exe" }
$specArgs = @{
  llamacpp = @('-md', "`"$dg`"", '--spec-type', 'draft-simple', '--spec-draft-n-max', "$K", '--spec-draft-n-min', '0', '--spec-draft-p-min', '0')
  ik       = @('-md', "`"$dg`"", '--spec-type', "draft:n_max=$K,n_min=0,p_min=0")
}
$env:BFI_THREADS = '8'
function Get-Load { [math]::Round(((Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 2 -MaxSamples 3).CounterSamples.CookedValue | Measure-Object -Average).Average, 1) }

function Invoke-Server([string]$eng, [string]$label, [string[]]$extra) {
  $port = 8093
  $log = "$out\$label-r$Round.server.log"
  $sargs = @('-m', "`"$tg`"", '-c', '4096', '-t', '8', '-np', '1', '--host', '127.0.0.1', '--port', "$port") + $extra
  $p = Start-Process $servers[$eng] -ArgumentList $sargs -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
  try {
    $deadline = (Get-Date).AddSeconds(180)
    while ($true) {
      try { if ((Invoke-WebRequest "http://127.0.0.1:$port/health" -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200) { break } } catch {}
      if ($p.HasExited) { throw "$label server exited: $(Get-Content "$log.err" -Tail 5 -ErrorAction SilentlyContinue)" }
      if ((Get-Date) -gt $deadline) { throw "$label server did not come up" }
      Start-Sleep -Milliseconds 500
    }
    node "$PSScriptRoot\llama-spec.mjs" "http://127.0.0.1:$port" $N $label | Out-File -Append "$out\$label.jsonl"
  } finally { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; Start-Sleep 2 }
}

$orders = @(@('bfi', 'llamacpp', 'ik'), @('llamacpp', 'ik', 'bfi'), @('ik', 'bfi', 'llamacpp'))
"round $Round start-load $(Get-Load) $(Get-Date -Format o)" | Add-Content "$out\load.txt"
foreach ($eng in $orders[($Round - 1) % 3]) {
  "  $eng load $(Get-Load)" | Add-Content "$out\load.txt"
  if ($eng -eq 'bfi') {
    & $bfi bench $tg --pp 1 --tg $N --draft-model $dg --draft-len $K 2>&1 | Out-File "$out\bfi-r$Round.md"
  } else {
    Invoke-Server $eng "$eng-plain" @()
    Invoke-Server $eng "$eng-draft" $specArgs[$eng]
  }
}
"round $Round end-load $(Get-Load) $(Get-Date -Format o)" | Add-Content "$out\load.txt"


