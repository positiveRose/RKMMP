[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$Runtime,
      [Parameter(Mandatory=$true)][string]$MonitoringRoot,
      [string]$Python=$env:RKMMP_PYTHON)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/scripts/rkmmp-python.ps1"
Invoke-RkmmpPython -Python $Python -Arguments @('-m','src.windows_monitoring_check',
    '--runtime',[IO.Path]::GetFullPath($Runtime),'--monitoring-root',[IO.Path]::GetFullPath($MonitoringRoot))
exit $LASTEXITCODE
