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
from src.observability import device_fallback, observe


class WorkerFailure(RuntimeError):
    code = "worker"


def run_stage(stage, audio, settings, work, warnings):
    config_path = work / 'settings.json'
    config_path.write_text(json.dumps(settings.to_dict()), encoding='utf-8')
    devices = ('cuda', 'cpu') if settings.device == 'auto' else (settings.device,)
    errors = []
    for device in devices:
        if errors and device == 'cpu':
            device_fallback(stage)
        result_path = work / f'{stage}_{device}.json'
        command = [sys.executable, '-m', 'src.worker', stage, str(audio), str(config_path), str(result_path), device]
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        try:
            with observe("audio", stage=stage, device=device):
                done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, timeout=14400)
                if done.returncode != 0:
                    raise WorkerFailure(f'{stage}/{device}: процесс завершился с кодом {done.returncode}.')
                try:
                    result = json.loads(result_path.read_text(encoding='utf-8'))
                    if not isinstance(result, dict):
                        raise ValueError
                except (ValueError, OSError):
                    raise WorkerFailure(f'{stage}/{device}: результат отсутствует или повреждён.') from None
        except subprocess.TimeoutExpired:
            errors.append(f'{stage}/{device}: превышено время ожидания (4 ч).')
        except WorkerFailure as error:
            errors.append(str(error))
        except OSError:
            errors.append(f'{stage}/{device}: запуск процесса недоступен.')
        else:
            if errors:
                warnings.extend(errors)
                warnings.append(f'{stage}: выполнен переход на CPU.')
            return result
        (work / f'{stage}_{device}_error.txt').write_text(errors[-1], encoding='utf-8')
    raise WorkerFailure('\n'.join(errors) + '\nПроверьте доступность локальных моделей и устройства.') from None


def process_recording(source: Path, settings: Settings, progress=None, source_name=None, *, output_dir=None, temporary_dir=None):
    with observe("audio") as measurement:
        return _process_recording(source, settings, progress, source_name, measurement,
                                  output_dir or OUTPUTS, temporary_dir)


def _process_recording(source, settings, progress, source_name, measurement, output_dir, temporary_dir):
    progress = progress or (lambda value, message: None)
    warnings = []
    archive = output_dir / ('processing_' + datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex)
    archive.mkdir(parents=True, exist_ok=False)
    (archive / 'source.json').write_text(json.dumps({'source': str(Path(source).resolve()),
        'source_name': source_name or Path(source).name, 'settings': settings.to_dict()},
        ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
    # Stages run sequentially in separate processes. A process exits before the next model loads.
    with tempfile.TemporaryDirectory(prefix='rkmm_stage1_', dir=temporary_dir) as temporary:
        work = Path(temporary)
        progress(5, 'Проверка и преобразование аудиодорожки')
        with observe('audio', stage='prepare', device='cpu'):
            audio, duration = prepare_audio(source, work)
        measurement.audio(duration)
        progress(15, 'Акустическая диаризация Community-1')
        diar = run_stage('diarization', audio, settings, archive, warnings)
        regular, exclusive, speakers = normalize_speakers([Turn(**t) for t in diar['regular']], [Turn(**t) for t in diar['exclusive']])
        progress(50, 'Распознавание русской речи faster-whisper')
        transcription = run_stage('transcription', audio, settings, archive, warnings)
        segments = [TranscriptSegment(s['start'], s['end'], s['text'], [Word(**w) for w in s['words']]) for s in transcription['segments']]
        diagnostics = list(transcription.get('diagnostics', []))
        with observe('audio', stage='alignment', device='cpu'):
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
             'processing_artifacts': archive.name if temporary_dir else str(archive), **details})
        dialogue.metadata['versions'] = {}
        for name in ('pyannote.audio', 'torch', 'torchaudio', 'faster-whisper', 'ctranslate2', 'av'):
            try:
                dialogue.metadata['versions'][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                dialogue.metadata['versions'][name] = None
        progress(95, 'Создание DOCX, TXT и JSON')
        with observe('audio', stage='export', device='cpu'):
            paths = export_documents(dialogue, output_dir)
        progress(100, 'Обработка завершена')
        return dialogue, paths
