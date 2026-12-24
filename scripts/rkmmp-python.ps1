$script:RkmmpRepo = Split-Path -Parent $PSScriptRoot

function Assert-RkmmpPrivatePath {
    param([string]$Path)
    if ($Path -notmatch '^[A-Za-z]:[\\/]') { throw 'Profile paths must be absolute.' }
    $item = Get-Item -LiteralPath $Path -ErrorAction Stop
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Unexpected profile link.' }
    $acl = Get-Acl -LiteralPath $item.FullName
    if ($acl.GetOwner([Security.Principal.SecurityIdentifier]) -ne [Security.Principal.WindowsIdentity]::GetCurrent().User) {
        throw 'The profile and its runtime must belong to the operator.'
    }
    $rules = $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])
    foreach ($rule in $rules) {
        if ($rule.AccessControlType -eq 'Allow' -and
            $rule.IdentityReference.Value -in @('S-1-1-0','S-1-5-11','S-1-5-32-545') -and
            ([int]$rule.FileSystemRights -band 0xD0146)) {
            throw 'The profile or interpreter is writable by a broad group.'
        }
    }
    return $item.FullName
}

function Resolve-RkmmpPython {
    param([string]$Python)
    if ($Python) {
        return (Get-Command $Python -CommandType Application -ErrorAction Stop).Source
    }
    $file = $env:RKMMP_PROFILE
    if (!$file) {
        $file = Join-Path (Split-Path -Parent $script:RkmmpRepo) '.rkmmp-profile\profile.json'
    }
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) {
        throw 'Missing RKMMP profile. Set RKMMP_PROFILE, RKMMP_PYTHON or pass -Python explicitly. PATH fallback is disabled.'
    }
    $null = Assert-RkmmpPrivatePath (Split-Path -Parent $file)
    $file = Assert-RkmmpPrivatePath $file
    $profileData = Get-Content -LiteralPath $file -Raw -Encoding UTF8 | ConvertFrom-Json
    if (!$profileData.python -or $profileData.python -notmatch '[\\/]python\.exe$') {
        throw 'Expected an absolute python.exe path in the profile.'
    }
    $exe = Assert-RkmmpPrivatePath $profileData.python
    $scripts = Assert-RkmmpPrivatePath (Split-Path -Parent $exe)
    $null = Assert-RkmmpPrivatePath (Split-Path -Parent $scripts)
    if ($profileData.hf_home) {
        $env:HF_HOME = Assert-RkmmpPrivatePath $profileData.hf_home
        $env:HF_HUB_CACHE = Join-Path $env:HF_HOME 'hub'
        $env:HUGGINGFACE_HUB_CACHE = $env:HF_HUB_CACHE
    }
    if ($profileData.e5) {
        $env:RKMMP_RAG_E5 = Assert-RkmmpPrivatePath $profileData.e5
    }
    if ($profileData.cuda12_bin) {
        $env:RKMMP_CUDA12_BIN = Assert-RkmmpPrivatePath $profileData.cuda12_bin
        foreach ($dll in 'cublas64_12.dll','cublasLt64_12.dll','cudart64_12.dll') {
            $null = Assert-RkmmpPrivatePath (Join-Path $env:RKMMP_CUDA12_BIN $dll)
        }
    }
    $env:RKMMP_E5_PYTHON = $exe
    return $exe
}

function Invoke-RkmmpPython {
    param([string]$Python, [string[]]$Arguments)
    $names = 'PATH','VIRTUAL_ENV','PYTHONHOME','RKMMP_PYTHON','RKMMP_E5_PYTHON',
             'HF_HOME','HF_HUB_CACHE','HUGGINGFACE_HUB_CACHE','RKMMP_RAG_E5','RKMMP_CUDA12_BIN'
    $saved = @{}
    foreach ($name in $names) { $saved[$name] = [Environment]::GetEnvironmentVariable($name) }
    Push-Location -LiteralPath $script:RkmmpRepo
    try {
        $exe = Resolve-RkmmpPython $Python
        $scripts = Split-Path -Parent $exe
        $env:VIRTUAL_ENV = Split-Path -Parent $scripts
        $env:PYTHONHOME = ''
        $env:PATH = "$scripts;$env:SystemRoot\System32;$env:SystemRoot\System32\WindowsPowerShell\v1.0;$env:SystemRoot"
        if ($env:RKMMP_CUDA12_BIN) { $env:PATH = "$env:RKMMP_CUDA12_BIN;$env:PATH" }
        $env:RKMMP_PYTHON = $exe
        & $exe -B -X utf8 @Arguments
        $code = $LASTEXITCODE
    } finally {
        Pop-Location
        foreach ($name in $names) {
            [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
        }
    }
    if ($code -ne 0) { exit $code }
}
