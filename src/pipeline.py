from datetime import datetime, timezone
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import importlib.metadata
import uuid
from config import ROOT, Settings, OUTPUTS
from src.audio_processor import prepare_audio
from src.alignment import align, normalize_speakers, overlapping_intervals
from src.models import Dialogue, TranscriptSegment, Turn, Word
from src.document_export import export_documents
from src.diagnostics import result_diagnostics


def run_stage(stage, audio, settings, work, warnings):
    config_path = work / 'settings.json'
    config_path.write_text(json.dumps(settings.to_dict()), encoding='utf-8')
    devices = ['cuda', 'cpu'] if settings.device == 'auto' else [settings.device]
    errors = []
    for device in devices:
        result_path = work / f'{stage}_{device}.json'
        command = [sys.executable, '-m', 'src.worker', stage, str(audio), str(config_path), str(result_path), device]
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        try:
            done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, timeout=14400)
        except subprocess.TimeoutExpired:
            errors.append(f'{stage}/{device}: превышено время ожидания (4 часа).')
            (work / f'{stage}_{device}_error.txt').write_text(errors[-1], encoding='utf-8')
            continue
        if done.returncode == 0 and result_path.is_file():
            if errors:
                warnings.extend(errors)
                warnings.append(f'{stage}: выполнен переход на CPU.')
            return json.loads(result_path.read_text(encoding='utf-8'))
        detail = done.stderr.decode('utf-8', errors='replace')[-3000:]
        token = os.getenv('HF_TOKEN')
        if token:
            detail = detail.replace(token, '[скрыто]')
        errors.append(f'{stage}/{device} (код {done.returncode}): {detail}')
        (work / f'{stage}_{device}_error.txt').write_text(errors[-1], encoding='utf-8')
    raise RuntimeError('\n'.join(errors) + '\nДля Community-1 проверьте доступ к модели и HF_TOKEN в .env. Для CUDA проверьте библиотеки и попробуйте CPU.')


def process_recording(source: Path, settings: Settings, progress=None, source_name=None):
    progress = progress or (lambda value, message: None)
    warnings = []
    archive = OUTPUTS / ('processing_' + datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex)
    archive.mkdir(parents=True, exist_ok=False)
    (archive / 'source.json').write_text(json.dumps({'source': str(Path(source).resolve()),
        'source_name': source_name or Path(source).name, 'settings': settings.to_dict()},
        ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
    # Stages run sequentially in separate processes. A process exits before the next model loads.
    with tempfile.TemporaryDirectory(prefix='rkmm_stage1_') as temporary:
        work = Path(temporary)
        progress(5, 'Проверка и преобразование аудиодорожки')
        audio, duration = prepare_audio(source, work)
        progress(15, 'Акустическая диаризация Community-1')
        diar = run_stage('diarization', audio, settings, archive, warnings)
        regular, exclusive, speakers = normalize_speakers([Turn(**t) for t in diar['regular']], [Turn(**t) for t in diar['exclusive']])
        progress(50, 'Распознавание русской речи faster-whisper')
        transcription = run_stage('transcription', audio, settings, archive, warnings)
        segments = [TranscriptSegment(s['start'], s['end'], s['text'], [Word(**w) for w in s['words']]) for s in transcription['segments']]
        diagnostics = list(transcription.get('diagnostics', []))
        aligned = align(segments, regular, exclusive, settings.merge_gap, settings.min_speaker_coverage, diagnostics)
        details = result_diagnostics(transcription, segments, regular, duration, diagnostics)
        warnings.extend(details.pop('warnings'))
        progress(85, 'Сопоставление слов и говорящих')
        dialogue = Dialogue(source_name or Path(source).name, transcription['language'], duration,
            datetime.now(timezone.utc).isoformat(), speakers,
            aligned,
            regular, exclusive, overlapping_intervals(regular),
            {'settings': settings.to_dict(), 'diarization_device': diar['device'],
             'transcription_device': transcription['device'], 'compute_type': transcription['compute_type'],
             'warnings': warnings, 'manual_edits': False,
             'processing_artifacts': str(archive), **details})
        dialogue.metadata['versions'] = {}
        for name in ('pyannote.audio', 'torch', 'torchaudio', 'faster-whisper', 'ctranslate2', 'av'):
            try:
                dialogue.metadata['versions'][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                dialogue.metadata['versions'][name] = None
        progress(95, 'Создание DOCX, TXT и JSON')
        paths = export_documents(dialogue, OUTPUTS)
        progress(100, 'Обработка завершена')
        return dialogue, paths
