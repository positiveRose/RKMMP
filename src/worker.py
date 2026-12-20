"""Isolated ML process: releases all VRAM and contains native CUDA failures."""
import json
from pathlib import Path
import sys
from config import Settings


def main():
    stage, audio, config_path, result_path, device = sys.argv[1:]
    settings = Settings(**json.loads(Path(config_path).read_text(encoding='utf-8')))
    if stage == 'diarization':
        from src.diarization import diarize
        result = diarize(audio, settings, device)
    elif stage == 'transcription':
        from src.transcription import transcribe
        result = transcribe(audio, settings, device)
    else:
        raise ValueError('Неизвестный ML этап.')
    target = Path(result_path)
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
