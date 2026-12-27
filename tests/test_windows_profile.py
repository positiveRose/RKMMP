import json
import os
from pathlib import Path
import sys

import pytest


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell and ACLs")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_missing_profile_does_not_use_python_on_path(tmp_path, powershell_probe, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "SYNTHETIC_ISOLATION_MARKER")
    result = powershell_probe(
        "$ErrorActionPreference='Stop'; . ./rkmmp-python.ps1; Resolve-RkmmpPython",
        cwd=SCRIPTS, RKMMP_PROFILE=str(tmp_path / "missing.json"),
        RKMMP_PYTHON="", PATH=str(Path(sys.executable).parent))
    assert result.returncode != 0
    assert b"Missing RKMMP profile" in result.stderr


def test_profile_precedes_active_venv_and_honors_explicit_python(tmp_path, powershell_probe):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"python": str(tmp_path / "Scripts" / "python.exe")}))
    command = """
    $ErrorActionPreference='Stop'
    . ./rkmmp-python.ps1
    function Assert-RkmmpPrivatePath($Path) { return $Path }
    if ((Resolve-RkmmpPython) -ne (Get-Content $env:RKMMP_PROFILE -Raw | ConvertFrom-Json).python) { exit 1 }
    if ((Resolve-RkmmpPython $env:TEST_PYTHON) -ne $env:TEST_PYTHON) { exit 2 }
    """
    result = powershell_probe(command, cwd=SCRIPTS, RKMMP_PROFILE=str(profile),
                              RKMMP_PYTHON="", VIRTUAL_ENV=str(tmp_path / "old"),
                              TEST_PYTHON=sys.executable)
    assert result.returncode == 0


def test_profile_probe_excludes_provider_credentials(tmp_path, powershell_probe, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "SYNTHETIC_ISOLATION_MARKER")
    monkeypatch.setenv("HF_TOKEN", "SYNTHETIC_ISOLATION_MARKER")
    result = powershell_probe("if ($env:DEEPSEEK_API_KEY -or $env:HF_TOKEN) { exit 1 }",
                              cwd=tmp_path)
    assert result.returncode == 0
