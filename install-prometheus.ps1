[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$Root,[string]$Python=$env:RKMMP_PYTHON,[string]$Archive)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/scripts/rkmmp-python.ps1"
$command = @('-m','src.windows_monitoring','prometheus','--root',[IO.Path]::GetFullPath($Root))
if($Archive) { $command += @('--archive',[IO.Path]::GetFullPath($Archive)) }
Invoke-RkmmpPython -Python $Python -Arguments $command
exit $LASTEXITCODE
