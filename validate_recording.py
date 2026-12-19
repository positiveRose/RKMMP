"""Real model acceptance helper; does not claim measured recognition accuracy."""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
from config import ROOT, Settings
from src.pipeline import process_recording
from src.models import Dialogue


def validate(path, model='small', device='auto', num_speakers=None):
    dialogue, paths = process_recording(path, Settings(model=model, device=device, num_speakers=num_speakers),
        lambda p, text: print(f'{p}% {text}', flush=True))
    saved = Dialogue.from_dict(json.loads(paths['json'].read_text(encoding='utf-8')))
    ids = []
    for s in saved.segments:
        if s.speaker is not None and (not ids or ids[-1] != s.speaker):
            ids.append(s.speaker)
    returning = any(ids[i] == ids[i + 2] and ids[i] != ids[i + 1] for i in range(len(ids) - 2))
    from docx import Document
    document = Document(paths['docx'])
    report = {'time': datetime.now(timezone.utc).isoformat(), 'source': path.name,
              'pipeline_completed': True,
              'models_ran': False if dialogue.metadata.get('transcription_device') == 'not_used' else None,
              'models_ran_note': 'False: ASR пропущен; null: факт нейросетевого вычисления обеих моделей отдельно не наблюдался.',
              'settings': dialogue.metadata['settings'],
              'devices': {k: dialogue.metadata[k] for k in ['diarization_device', 'transcription_device']},
              'speaker_count': len(dialogue.speakers), 'segment_count': len(dialogue.segments),
              'returning_speaker_pattern_detected': returning,
              'json_roundtrip': saved.to_dict() == dialogue.to_dict(),
              'docx_readable': bool(document.paragraphs), 'txt_readable': bool(paths['txt'].read_text(encoding='utf-8')),
              'exports': {k: str(v) for k, v in paths.items()},
              'quality_status': 'Требуется ручная проверка по исходной записи. WER/CER/DER не измерены.'}
    target = paths['json'].parent / 'validation.json'
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Проверка реальных моделей на тестовом диалоге A–B–A')
    parser.add_argument('source', type=Path)
    parser.add_argument('--model', default='small')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--num-speakers', type=int)
    args = parser.parse_args()
    try:
        print(json.dumps(validate(args.source, args.model, args.device, args.num_speakers), ensure_ascii=False, indent=2))
    except Exception as exc:
        parser.exit(1, f'Ошибка приёмки: {exc}\n')
