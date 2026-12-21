$script:RkmmpRepo = Split-Path -Parent $PSScriptRoot
function Invoke-RkmmpPython {
    param([string]$Python, [string[]]$Arguments)
    if (-not $Python) { $Python = 'python' }
    $tool = Get-Command $Python -CommandType Application -ErrorAction Stop
    Push-Location -LiteralPath $script:RkmmpRepo
    try {
        & $tool.Source -B -X utf8 @Arguments
        $code = $LASTEXITCODE
    } finally { Pop-Location }
    if ($code -ne 0) { exit $code }
}
