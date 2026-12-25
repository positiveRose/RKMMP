[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Runtime,
    [ValidateSet('Demo','Apps','Monitoring','Full')][string]$Profile = 'Demo',
    [string]$Python = $env:RKMMP_PYTHON,
    [string]$AuthRoot,
    [string]$AudioSecrets,
    [string]$RagSecrets,
    [string]$MonitoringRoot,
    [int]$PortOffset = 0,
    [switch]$WithMonitoring,
    [switch]$CpuOnly
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/scripts/rkmmp-python.ps1"
$command = @('-m','src.windows_stand','start','--runtime',[IO.Path]::GetFullPath($Runtime),
    '--profile',$Profile.ToLowerInvariant(),'--offset',"$PortOffset")
foreach($option in @(@('--auth-root',$AuthRoot),@('--audio-secrets',$AudioSecrets),
    @('--rag-secrets',$RagSecrets),@('--monitoring-root',$MonitoringRoot))) {
    if($option[1]) { $command += @($option[0],[IO.Path]::GetFullPath($option[1])) }
}
if($WithMonitoring) { $command += '--with-monitoring' }
if($CpuOnly) { $command += '--cpu-only' }
Invoke-RkmmpPython -Python $Python -Arguments $command
exit $LASTEXITCODE
