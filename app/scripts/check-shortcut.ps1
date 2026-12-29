# The CI runner performs a fresh per-user installation without specifying desktopicon.
param([Parameter(Mandatory)][string]$InstallDir)
$ErrorActionPreference = 'Stop'
$link = Join-Path ([Environment]::GetFolderPath('DesktopDirectory')) 'BuilderForce Desktop.lnk'
$exe = Join-Path $InstallDir 'BuilderForce Desktop.exe'
if (!(Test-Path -LiteralPath $link -PathType Leaf) -or !(Test-Path -LiteralPath $exe -PathType Leaf)) {
    throw 'Expected BuilderForce Desktop.exe and its desktop shortcut'
}
$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($link)
if ($shortcut.TargetPath -ne $exe -or $shortcut.Arguments) {
    throw "Unexpected desktop target $($shortcut.TargetPath)"
}
$icon = ($shortcut.IconLocation -split ',')[0]
if ($icon -and $icon -ne $exe) { throw "Unexpected desktop icon source $icon" }
Write-Output "Verified $link targets $exe"

# Require a rendered Welcome editor, not just an installed executable.
$profileDir = Join-Path $env:TEMP ("synapse-first-run-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $profileDir | Out-Null
$stderr = Join-Path $profileDir 'stderr.txt'
$stdout = Join-Path $profileDir 'stdout.txt'
$startup = Start-Process -FilePath $exe -ArgumentList @(
    ('"--user-data-dir=' + $profileDir + '"'), ('"--extensions-dir=' + $profileDir + '\extensions"'),
    '--new-window', '--locale=en', '--verbose', '--disable-telemetry', '--disable-updates'
) -RedirectStandardError $stderr -RedirectStandardOutput $stdout -PassThru
try {
    $deadline = [DateTime]::UtcNow.AddSeconds(120)
    do {
        Start-Sleep -Seconds 2
        $startup.Refresh()
        if ($startup.HasExited) { break }
        $logs = Get-ChildItem -LiteralPath $profileDir -Filter '*.log' -Recurse -File |
            Where-Object { $_.Name -in 'renderer.log', 'exthost.log' }
        $welcome = $logs | Select-String -Quiet -SimpleMatch 'BuilderForce Desktop Welcome starter rendered'
        $activation = $logs | Select-String -Quiet -SimpleMatch 'BuilderForce Desktop activation completed'
        if ($welcome -and $activation) {
            Write-Output 'Verified BuilderForce Desktop Welcome starter and completed BuilderForce activation'
            return
        }
    } while ([DateTime]::UtcNow -lt $deadline)
    $logs | ForEach-Object { Write-Output $_.FullName }
    Get-Content -LiteralPath $stderr, $stdout | Select-String 'Uncaught|TypeError|ReferenceError|ERROR:|activate extension' |
        Select-Object -Last 10 | ForEach-Object { Write-Output $_.Line.Substring(0, [Math]::Min(350, $_.Line.Length)) }
    throw "Welcome rendered: $welcome. BuilderForce activated: $activation. Exited: $($startup.HasExited)"
} finally {
    if (!$startup.HasExited) { [void]$startup.CloseMainWindow() }
}
