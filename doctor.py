"""Save reproducible environment evidence without exposing credentials."""
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import shutil
from datetime import datetime, timezone
from config import ROOT, AI_STORAGE
from src.audio_processor import ffmpeg_path


def isolated(code):
    try:
        run = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                             encoding='utf-8', errors='replace', timeout=120)
        return {'exit_code': run.returncode, 'stdout': run.stdout.strip(), 'stderr': run.stderr[-4000:]}
    except subprocess.TimeoutExpired:
        return {'error': 'timeout'}


def diagnose():
    packages = {}
    for name in ['torch', 'torchaudio', 'pyannote.audio', 'faster-whisper', 'ctranslate2',
                 'soundfile', 'python-docx', 'streamlit', 'imageio-ffmpeg', 'numpy', 'torchcodec', 'av']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    report = {'time': datetime.now(timezone.utc).isoformat(), 'platform': platform.platform(),
              'python': sys.version, 'executable': sys.executable, 'packages': packages,
              'disk_free_bytes': shutil.disk_usage(ROOT).free}
    try:
        smi = subprocess.run(['nvidia-smi', '--query-gpu=name,compute_cap,memory.total,driver_version',
                              '--format=csv'], capture_output=True, text=True, timeout=15)
        report['nvidia_smi'] = {'exit_code': smi.returncode, 'stdout': smi.stdout.strip(), 'stderr': smi.stderr.strip()}
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        report['nvidia_smi'] = {'error': type(exc).__name__}
    report['torch_test'] = isolated('import json; from src.runtime import torch_probe; print(json.dumps(torch_probe()))')
    report['ctranslate2_detection'] = isolated("from src.runtime import configure_cuda_dlls; configure_cuda_dlls(); import ctranslate2 as c; print('version:',c.__version__); print('cuda_devices:',c.get_cuda_device_count()); print('cpu_types:',sorted(c.get_supported_compute_types('cpu'))); print('cuda_types:',sorted(c.get_supported_compute_types('cuda')) if c.get_cuda_device_count() else [])")
    report['ctranslate2_note'] = 'Обнаружение и типы вычислений не заменяют запуск WhisperModel и декодирование.'
    try:
        path = ffmpeg_path()
        ff = subprocess.run([path, '-version'], capture_output=True, text=True, timeout=15)
        report['ffmpeg'] = {'path': path, 'exit_code': ff.returncode, 'version': ff.stdout.splitlines()[0]}
    except Exception as exc:
        report['ffmpeg'] = {'error': str(exc)}
    return report


if __name__ == '__main__':
    report = diagnose()
    target = AI_STORAGE / 'environment_report.json'
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=True, indent=2))
