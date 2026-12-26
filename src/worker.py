"""Isolated ML process: releases all VRAM and contains native CUDA failures."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from config import Settings


def main():
    stage, audio, config_path, result_path, device = sys.argv[1:]
    settings = Settings(**json.loads(Path(config_path).read_text(encoding='utf-8')))
    gpu = os.environ.get('RKMMP_JOB_GPU_LOCK')
    if device == 'cuda' and gpu:
        from src.audio_checkpoint import process_lock
        lock = process_lock(Path(gpu), timeout=14400)
    else:
        lock = nullcontext()
    # This entry point runs in a dedicated subprocess. Keep the CUDA lock open
    # until interpreter shutdown, including serialization and failure handling.
    if device == "cuda" and gpu and __name__ == "__main__":
        global _gpu_slot
        _gpu_slot = lock
        lock.__enter__()
        lock = nullcontext()
    with lock:
        result = infer(stage, audio, settings, device)
        publish(result, Path(result_path))


def infer(stage, audio, settings, device):
    if stage == 'diarization':
        from src.diarization import diarize
        return diarize(audio, settings, device)
    elif stage == 'transcription':
        from src.transcription import transcribe
        return transcribe(audio, settings, device)
    else:
        raise ValueError('Неизвестный ML этап.')


def publish(result, target):
    staged = target.with_suffix(".pending")
    try:
        staged.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        print("Speech worker failed", file=sys.stderr)
        sys.exit(1)
