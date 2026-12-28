$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) { $python = 'python' }
& $python (Join-Path $PSScriptRoot 'run_local.py') @args
exit $LASTEXITCODE