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
