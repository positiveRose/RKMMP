"""Start a single-owner RKMMP site with a supervised audio worker."""
import argparse
import os
from pathlib import Path
import sys
import sqlite3

ROOT = Path(__file__).resolve().parent


def options():
    parser = argparse.ArgumentParser(description="РКММП • локальная обработка и поиск")
    parser.add_argument("--port", type=int, default=8510, help="Порт на 127.0.0.1 (по умолчанию 8510)")
    parser.add_argument("--home", type=Path, default=Path(os.environ.get("LOCALAPPDATA") or Path.home()))
    parser.add_argument("--hf-home", type=Path, help="Каталог кеша Hugging Face с моделями")
    parser.add_argument("--cuda12-bin", type=Path, help="Каталог проверенных библиотек CUDA 12 для CTranslate2")
    parser.add_argument("--e5", type=Path, help="Локальный снимок multilingual-e5-small")
    parser.add_argument("--monitoring-root", type=Path, help="Проверенная установка Prometheus и Grafana")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Порт должен быть от 1 до 65535.")
    return args


def isolate():
    # Keep only OS essentials. In particular, do this before importing config or Streamlit.
    keep = {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "PATH", "PATHEXT", "COMSPEC", "USERPROFILE",
            "HOME", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "LANG", "LC_ALL", "DISPLAY",
            "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS", "CUDA_VISIBLE_DEVICES",
            "LD_LIBRARY_PATH", "TEMP", "TMP", "TMPDIR"}
    for key in list(os.environ):
        if key.upper() not in keep:
            del os.environ[key]
    os.environ.update(RKMMP_CHILD_ROLE="local", RKMMP_AUTH_MODE="local", PYTHONUTF8="1",
                      PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      PYANNOTE_METRICS_ENABLED="0", STREAMLIT_BROWSER_GATHER_USAGE_STATS="false")
    sys.dont_write_bytecode = True


def configure(root, args):
    import tempfile
    from src.access import private_path
    from src.rag.embeddings import REVISION

    def folder(name):
        path = private_path(root / name)
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        return str(path)

    tmp = folder("tmp")
    hf = str(args.hf_home.absolute()) if args.hf_home else folder("models/huggingface")
    e5 = args.e5.absolute() if args.e5 else root / "models/e5" / REVISION
    os.environ.update(TEMP=tmp, TMP=tmp, TMPDIR=tmp, XDG_CACHE_HOME=folder("cache"),
                      TORCH_HOME=folder("cache/torch"), CUDA_CACHE_PATH=folder("cache/cuda"),
                      TRITON_CACHE_DIR=folder("cache/triton"), TORCHINDUCTOR_CACHE_DIR=folder("cache/inductor"),
                      RKMMP_STORAGE=folder("storage"), RKMMP_INPUTS=folder("inputs"),
                      RKMMP_OUTPUTS=folder("outputs"), RKMMP_AUTH_ROOT=str(root / "accounts"),
                      RKMMP_LOG_DIR=folder("logs"), HF_HOME=hf, HF_HUB_CACHE=str(Path(hf) / "hub"),
                      RKMMP_RAG_E5=str(e5), STREAMLIT_CONFIG_DIR=folder("streamlit"))
    if args.cuda12_bin:
        cuda = private_path(args.cuda12_bin.absolute())
        for library in ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll"):
            if not private_path(cuda / library).is_file():
                raise ValueError("Неполный комплект CUDA 12")
        os.environ["RKMMP_CUDA12_BIN"] = str(cuda)
        os.environ["PATH"] = str(cuda) + os.pathsep + os.environ["PATH"]
    tempfile.tempdir = tmp


def main():
    args = options()
    isolate()
    try:
        from src.local_profile import create_profile
        from src.audio_checkpoint import process_lock
        from src.storage_space import system_warning
        from src.windows_stand import local_disk
        root, subject = create_profile(args.home)
        configure(root, args)
        if system_warning():
            print("Внимание: проверьте свободное место на системном диске.")
        with process_lock(root / "launcher.lock"):
            local_disk(root)
            from src.local_runtime import serve
            serve(root, subject, args.monitoring_root, port=args.port)
    except KeyboardInterrupt:
        return 0
    except ImportError:
        print("Не хватает зависимостей. Установите requirements-core.txt в выбранное окружение.")
    except TimeoutError:
        print("Сайт уже запущен. Для повторного входа нажмите Enter в первом окне.")
    except (OSError, RuntimeError, ValueError, TypeError, sqlite3.Error) as error:
        print("Запуск остановлен. Проверьте права, свободное место, профиль и порт", args.port,
              type(error).__name__)
    else:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
