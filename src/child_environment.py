"""Explicit child-process environments. Keep provider credentials out of unrelated services."""
import os
from pathlib import Path

_SYSTEM = ("SystemRoot", "WINDIR", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL")
_RUNTIME = ("PATH", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA",
            "PYTHONUTF8", "PYTHONIOENCODING", "PYTHONDONTWRITEBYTECODE", "VIRTUAL_ENV",
            "RKMMP_STORAGE", "RKMMP_AUTH_ROOT", "RKMMP_AUTH_MODE", "RKMMP_OIDC_ISSUER",
            "RKMMP_METRICS", "RKMMP_LOG_LEVEL", "RKMMP_LOG_DIR", "RKMMP_CUDA12_BIN",
            "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "HF_HOME", "HF_HUB_CACHE",
            "HUGGINGFACE_HUB_CACHE", "HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY",
            "CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "PYTHONPYCACHEPREFIX", "HF_HUB_DISABLE_IMPLICIT_TOKEN", "TRANSFORMERS_OFFLINE",
            "TORCH_HOME", "XDG_CACHE_HOME")
_AUDIO = ("FFMPEG_PATH", "IMAGEIO_FFMPEG_EXE", "RKMMP_INPUTS", "RKMMP_OUTPUTS")
_RAG = ("RKMMP_RAG_E5", "RKMMP_RAG_E5_DEVICE", "RKMMP_RAG_PROVIDER", "RKMMP_RAG_MODEL", "RKMMP_RAG_LLM_PORT", "RKMMP_DEEPSEEK_POLICY",
        "RKMMP_DEEPSEEK_LEDGER", "RKMMP_LLM_CONNECT_TIMEOUT", "RKMMP_LLM_READ_TIMEOUT",
        "RKMMP_LLM_DEADLINE", "RKMMP_LLM_BREAKER_THRESHOLD", "RKMMP_LLM_BREAKER_COOLDOWN",
        "DEEPSEEK_API_KEY")


def child_environment(component):
    names = _SYSTEM
    if component in {"supervisor", "audio", "worker", "rag", "diarization", "transcription", "inference"}:
        names += _RUNTIME
    if component in {"supervisor", "worker", "audio"}:
        from src.audio_jobs import Limits
        names += _AUDIO + tuple("RKMMP_JOB_" + name.upper() for name in Limits.__dataclass_fields__)
    if component in {"supervisor", "rag"}:
        names += _RAG
    if component == "inference":
        names += ("RKMMP_RAG_E5",)
    if component in {"supervisor", "worker", "diarization"}:
        names += ("HF_TOKEN",)
    values = {name: os.environ[name] for name in names if name in os.environ}
    if component in {"audio", "worker", "diarization", "transcription", "rag", "inference"}:
        values["RKMMP_CHILD_ROLE"] = component
    return values


def powershell():
    root = Path(os.environ["SystemRoot"])
    if not root.is_absolute():
        raise ValueError("Invalid system directory")
    return str(root / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")
