"""Real backend smoke tests on generated silence, never a quality benchmark."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import wave
import math
from array import array
from config import Settings, AI_STORAGE
from src.pipeline import run_stage


def run(model='tiny', device='cpu'):
    report = {'time': datetime.now(timezone.utc).isoformat(), 'input': 'generated 2 s silence and 440 Hz tone, PCM 16 kHz',
              'quality_test': False, 'note': 'Не заменяет реальную запись двух голосов и проверку качества. При VAD весь сигнал может быть отброшен без вычислений Whisper; размещение модели на CUDA не доказывает CUDA-инференс.'}
    with tempfile.TemporaryDirectory(prefix='rkmm_ml_smoke_') as folder:
        work = Path(folder)
        audio = work / 'silence.wav'
        with wave.open(str(audio), 'wb') as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(16000)
            writer.writeframes(b'\x00' * 16000 * 2 * 2)
        tone = work / 'tone.wav'
        with wave.open(str(tone), 'wb') as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(16000)
            writer.writeframes(array('h', (int(3000 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(32000))).tobytes())
        for name, stage, vad in [('asr_vad', 'transcription', True),
                                 ('asr_decoder', 'transcription', False),
                                 ('digital_silence', 'transcription', False),
                                 ('diarization', 'diarization', True)]:
            print(f'Проверка {name}...', flush=True)
            warnings = []
            try:
                source = tone if name.startswith('asr_') else audio
                result = run_stage(stage, source, Settings(model=model, device=device, vad_filter=vad), work, warnings)
                report[name] = {'stage_completed': True, 'ran': 'skipped' not in result,
                                'input': source.name, 'result': result, 'warnings': warnings}
            except Exception as exc:
                report[name] = {'ran': False, 'error': str(exc)}
    target = AI_STORAGE / 'ml_smoke_report.json'
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Диагностика реальных ML-компонентов на тишине')
    parser.add_argument('--model', default='tiny')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cpu')
    args = parser.parse_args()
    run(args.model, args.device)
