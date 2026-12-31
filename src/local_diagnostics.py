"""Read-only local diagnostics. No provider requests or model downloads."""
from collections import Counter
import importlib.metadata
import json
import os
import time
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from src.access import private_path
from src.audio_processor import ffmpeg_path
from src.child_environment import child_environment
from src.storage_space import volume


def packages():
    result = {}
    for package in ("streamlit", "torch", "torchaudio", "pyannote.audio", "faster-whisper",
                    "ctranslate2", "av", "transformers", "soundfile"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def probe():
    """Probe the isolated runtime only when requested, without loading model weights."""
    code = """import json,torch
available = torch.cuda.is_available()
info = dict(gpu=available, cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(0) if available else None)
if available:
    try:
        free, total = torch.cuda.mem_get_info()
        info["vram"] = [total-free, total]
    except RuntimeError:
        pass
print(json.dumps(info))"""
    result = {"gpu": False, "cuda": None, "device": None, "ct2": None}
    try:
        process = subprocess.run([sys.executable, "-I", "-B", "-c", code], env=child_environment("inference"),
                                 timeout=60, capture_output=True, check=True)
        result.update(json.loads(process.stdout))
    except (OSError, ValueError, subprocess.SubprocessError):
        result["gpu"] = None
    if result["gpu"]:
        try:
            code = ("from src.runtime import configure_cuda_dlls;configure_cuda_dlls();"
                    "import ctranslate2 as ct;print(int(bool(ct.get_supported_compute_types('cuda'))))")
            process = subprocess.run([sys.executable, "-B", "-c", code], env=child_environment("inference"),
                                     cwd=Path(__file__).resolve().parents[1], timeout=30,
                                     capture_output=True, check=True)
            result["ct2"] = process.stdout.strip() == b"1"
        except (OSError, ValueError, subprocess.SubprocessError):
            result["ct2"] = False
    try:
        process = subprocess.run([ffmpeg_path(), "-version"], env=child_environment("ffmpeg"),
                                 timeout=8, capture_output=True, check=True)
        result["ffmpeg"] = process.stdout.startswith(b"ffmpeg version")
    except (OSError, RuntimeError, subprocess.SubprocessError):
        result["ffmpeg"] = False
    return result


def resources():
    """Sample host-wide utilization on request, without loading ML models."""
    result = {}
    if os.name != "nt":
        return result

    import ctypes
    from ctypes import wintypes

    class Memory(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD),
                    ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                    ("other", ctypes.c_uint64 * 5)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    memory = Memory()
    memory.length = ctypes.sizeof(memory)
    if kernel.GlobalMemoryStatusEx(ctypes.byref(memory)) and memory.total:
        result["ram"] = (memory.total - memory.available, memory.total)

    def cpu():
        idle, system, user = (ctypes.c_uint64() for _ in range(3))
        if not kernel.GetSystemTimes(ctypes.byref(idle), ctypes.byref(system), ctypes.byref(user)):
            return None
        return idle.value, system.value + user.value

    first = cpu()
    time.sleep(.15)
    second = cpu()
    if first and second and second[1] > first[1]:
        busy = 1 - (second[0] - first[0]) / (second[1] - first[1])
        if 0 <= busy <= 1:
            result["cpu"] = round(busy * 100, 1)
    try:
        proc = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).with_name("local_nvml.py"))],
                              env=child_environment("diagnostics"), timeout=5, capture_output=True,
                              check=True, creationflags=subprocess.CREATE_NO_WINDOW)
        cards = json.loads(proc.stdout)
        if cards:
            result["gpu"] = cards
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return result


def storage(store):
    """Count each file once. SQLite payload sizes exclude unused pages and overhead."""
    owner = store.access.directory()
    sizes = Counter()
    seen = set()
    for folder in (owner / "jobs", owner / "results", store.root / "tmp"):
        if not folder.exists():
            continue
        for path in private_path(folder).rglob("*"):
            try:
                path = private_path(path)
                if not path.is_file():
                    continue
                stat = path.stat()
            except FileNotFoundError:
                continue
            identity = (stat.st_dev, stat.st_ino)
            if identity in seen:
                continue
            seen.add(identity)
            if path.name.startswith("source.") and path.suffix not in (".json", ".pending"):
                category = "Исходные записи"
            elif path.name == "transcript.json":
                category = "Расшифровки"
            elif path.name in ("transcript.txt", "transcript.docx", "transcript.docx.sha256", "transcript.sha256.json"):
                category = "Экспорты"
            else:
                category = "Временные файлы и контрольные точки"
            sizes[category] += stat.st_size
    with store.rag.store._connection() as db:
        db.execute("BEGIN")
        for table in ("docs", "document_versions"):
            sizes["Документы и версии"] += db.execute(
                f"SELECT coalesce(sum(length(CAST(payload AS BLOB))),0) FROM {table}").fetchone()[0]
        for table, field in (("dense", "vectors"), ("passages", "vector")):
            sizes["Векторные индексы"] += db.execute(
                f"SELECT coalesce(sum(length({field})),0) FROM {table}").fetchone()[0]
    volumes = {}
    for label, path in (("Данные", store.root), ("Временные файлы", Path(tempfile.gettempdir()))):
        key = volume(path)
        if key in volumes:
            volumes[key][0] += " и временные файлы"
        else:
            volumes[key] = [label, shutil.disk_usage(path).free]
    return sizes, list(volumes.values())
