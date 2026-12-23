# One round of the agent-loop TTFT benchmark: bfi (reuse + cold, interleaved per turn
# inside one process), llama.cpp b13628 llama-server and ik_llama.cpp llama-server
# (each: a fresh server for reuse = cache_prompt true, a fresh server for cold =
# cache_prompt false). Engines rotate order per round. 8 threads everywhere.
param([int]$Round, [string]$Model = 'Qwen3-0.6B-Q4_K_M', [int]$PrefixTokens = 2048, [int]$Turns = 5, [int]$Gen = 16)
$ErrorActionPreference = 'Stop'
$w = Split-Path -Parent $PSScriptRoot  # the bench folder: scripts/ and results/
$b = $env:BFI_BENCH_DIR  # holds models\, llamacpp\ (b13628) and ik\ (4b410dc) builds
$gguf = "$b\models\$Model.gguf"
$out = "$w\results\agent-$Model"
New-Item -ItemType Directory -Force $out | Out-Null
$prompts = "$out\prompts.json"
$bfi = if ($env:BFI_EXE) { $env:BFI_EXE } else { Join-Path $w "..\..\..\target\release\bfi.exe" }
$servers = @{ llamacpp = "$b\llamacpp\llama-server.exe"; ik = "$b\ik\src\build\bin\llama-server.exe" }
$env:BFI_THREADS = '8'

function Get-Load { [math]::Round(((Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 2 -MaxSamples 3).CounterSamples.CookedValue | Measure-Object -Average).Average, 1) }

function Invoke-Server([string]$eng, [string]$mode) {
  $port = 8091
  $log = "$out\$eng-$mode-r$Round.server.log"
  $p = Start-Process $servers[$eng] -ArgumentList '-m', "`"$gguf`"", '-c', '8192', '-t', '8', '-np', '1', '--host', '127.0.0.1', '--port', "$port" -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
  try {
    $deadline = (Get-Date).AddSeconds(120)
    while ($true) {
      try { if ((Invoke-WebRequest "http://127.0.0.1:$port/health" -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200) { break } } catch {}
      if ((Get-Date) -gt $deadline) { throw "$eng server did not come up" }
      Start-Sleep -Milliseconds 500
    }
    node "$PSScriptRoot\llama-agent.mjs" "http://127.0.0.1:$port" $prompts $mode $eng | Out-File -Append "$out\$eng-$mode.jsonl"
  } finally { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; Start-Sleep 2 }
}

$orders = @(@('bfi', 'llamacpp', 'ik'), @('llamacpp', 'ik', 'bfi'), @('ik', 'bfi', 'llamacpp'))
$order = $orders[($Round - 1) % 3]
"round $Round order $($order -join ',') start-load $(Get-Load) $(Get-Date -Format o)" | Add-Content "$out\load.txt"
foreach ($eng in $order) {
  "  $eng load $(Get-Load)" | Add-Content "$out\load.txt"
  if ($eng -eq 'bfi') {
    & $bfi bench-agent $gguf --prefix-tokens $PrefixTokens --turns $Turns --gen $Gen --dump-prompts $prompts 2>&1 | Out-File "$out\bfi-r$Round.md"
  } else {
    if (-not (Test-Path $prompts)) { throw 'prompts.json missing: run bfi first' }
    Invoke-Server $eng 'reuse'
    Invoke-Server $eng 'cold'
  }
}
"round $Round end-load $(Get-Load) $(Get-Date -Format o)" | Add-Content "$out\load.txt"
