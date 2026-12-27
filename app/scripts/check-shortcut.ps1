# The CI runner performs a fresh per-user installation without specifying desktopicon.
param([Parameter(Mandatory)][string]$InstallDir)
$ErrorActionPreference = 'Stop'
$link = Join-Path ([Environment]::GetFolderPath('DesktopDirectory')) 'Synapse.lnk'
$exe = Join-Path $InstallDir 'Synapse.exe'
if (!(Test-Path -LiteralPath $link -PathType Leaf) -or !(Test-Path -LiteralPath $exe -PathType Leaf)) {
    throw 'Expected Synapse.exe and its desktop shortcut'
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
        $title = $startup.MainWindowTitle
        $logs = Get-ChildItem -LiteralPath $profileDir -Filter 'exthost.log' -Recurse -File
        $activation = $logs | Select-String -SimpleMatch 'ExtensionService#_doActivateExtension builderforce.builderforce-ai'
        if ($title -like '*Welcome*Synapse*' -and $activation) {
            Write-Output "Verified $title and the start of BuilderForce activation"
            return
        }
    } while ([DateTime]::UtcNow -lt $deadline)
    Get-Content -LiteralPath $stderr, $stdout | Select-String 'Uncaught|TypeError|ReferenceError' |
        Select-Object -Last 5 | ForEach-Object { Write-Output $_.Line }
    throw "Synapse did not reach the Welcome editor and the start of BuilderForce activation. Window title was '$title'"
} finally {
    if (!$startup.HasExited) { [void]$startup.CloseMainWindow() }
}
