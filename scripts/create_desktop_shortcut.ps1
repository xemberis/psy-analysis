# Compatibility for the original installer.
[CmdletBinding()]
param([string]$DesktopDirectory = [Environment]::GetFolderPath('DesktopDirectory'))

& (Join-Path $PSScriptRoot 'install_desktop_shortcut.ps1') -DesktopDirectory $DesktopDirectory
