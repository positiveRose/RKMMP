"""Run an E5 module from an isolated Python environment."""
import os
from pathlib import Path
import runpy
import sys


def main():
    if len(sys.argv) < 2 or not sys.flags.isolated:
        raise SystemExit("Usage: E5_PYTHON -I -B rag_study/run_e5.py MODULE [ARGS ...]")
    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project))
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[name] = "1"
    sys.argv.pop(0)
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
