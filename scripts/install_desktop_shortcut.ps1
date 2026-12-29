# One target for both shortcut installers. Retain an existing custom icon.
[CmdletBinding()]
param([string]$DesktopDirectory = [Environment]::GetFolderPath('DesktopDirectory'))

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$entry = Join-Path $projectRoot 'run-desk.bat'
if (-not (Test-Path -LiteralPath $entry -PathType Leaf)) {
    throw "Missing desktop launcher: $entry"
}
$name = -join ((0x5FC3, 0x7406, 0x5206, 0x6790, 0x7CFB, 0x7EDF) | ForEach-Object { [char]$_ })
$path = Join-Path $DesktopDirectory ($name + '.lnk')
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($path)
if (-not (Test-Path -LiteralPath $path)) {
    $icon = Join-Path $projectRoot 'assets\app.ico'
    if (Test-Path -LiteralPath $icon -PathType Leaf) { $link.IconLocation = "$icon,0" }
}
$link.TargetPath = $entry
$link.Arguments = ''
$link.WorkingDirectory = $projectRoot
$link.WindowStyle = 7
$link.Description = $name
$link.Save()
Write-Output $path
