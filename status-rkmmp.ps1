[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$Runtime,[string]$Python = $env:RKMMP_PYTHON)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/scripts/rkmmp-python.ps1"
Invoke-RkmmpPython -Python $Python -Arguments @('-m','src.windows_stand','status','--runtime',[IO.Path]::GetFullPath($Runtime))
exit $LASTEXITCODE
