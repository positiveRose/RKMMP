from datetime import datetime, timezone
from pathlib import Path
import json
import os
import subprocess
from src.child_environment import child_environment
import sys
import tempfile
import importlib.metadata
import uuid
from config import ROOT, Settings, OUTPUTS
from src.audio_processor import prepare_audio
from src.audio_checkpoint import MAX_SESSION_EXPORT, checksum
from src.alignment import align, bounded_speakers, overlapping_intervals
from src.models import Dialogue, TranscriptSegment, Word
from src.document_export import export_documents
from src.diagnostics import result_diagnostics
from src.observability import device_fallback, observe


ALIGNMENT_REVISION = 2


class WorkerFailure(RuntimeError):
    code = "worker"


def run_stage(stage, audio, settings, work, warnings, *, runner=None, gpu_lock=None):
    config_path = work / 'settings.json'
    config_path.write_text(json.dumps(settings.to_dict()), encoding='utf-8')
    devices = ('cuda', 'cpu') if settings.device == 'auto' else (settings.device,)
    errors = []
    for device in devices:
        if errors and device == 'cpu':
            device_fallback(stage)
        result_path = work / f'{stage}_{device}.json'
        command = [sys.executable, '-m', 'src.worker', stage, str(audio), str(config_path), str(result_path), device]
        env = dict(child_environment(stage), PYTHONIOENCODING='utf-8')
        if gpu_lock and device == "cuda":
            env["RKMMP_JOB_GPU_LOCK"] = str(gpu_lock)
        try:
            with observe("audio", stage=stage, device=device):
                if runner is None:
                    done = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL, timeout=14400)
                else:
                    done = runner(command, cwd=ROOT, env=env, timeout=14400)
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
        except TimeoutError:
            raise
        except OSError:
            errors.append(f'{stage}/{device}: запуск процесса недоступен.')
        else:
            if errors:
                warnings.extend(errors)
                warnings.append(f'{stage}: выполнен переход на CPU.')
            return result
        (work / f'{stage}_{device}_error.txt').write_text(errors[-1], encoding='utf-8')
    raise WorkerFailure('\n'.join(errors) + '\nПроверьте доступность локальных моделей и устройства.') from None


def process_recording(source: Path, settings: Settings, progress=None, source_name=None, *, output_dir=None, temporary_dir=None, execution=None):
    with observe("audio") as measurement:
        return _process_recording(source, settings, progress, source_name, measurement,
                                  output_dir or OUTPUTS, temporary_dir, execution)


def _process_recording(source, settings, progress, source_name, measurement, output_dir, temporary_dir, execution):
    progress = progress or (lambda value, message: None)
    warnings = []
    archive = output_dir / ('processing_' + datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex)
    archive.mkdir(parents=True, exist_ok=False)
    (archive / 'source.json').write_text(json.dumps({'source': str(Path(source).resolve()),
        'source_name': source_name or Path(source).name, 'settings': settings.to_dict()},
        ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
    # Stages run sequentially in separate processes. A process exits before the next model loads.
    def stage(name, fn, *, validate=None):
        if execution:
            return execution.stage(name, fn, validate=validate)
        return fn()

    def model_stage(name, required):
        def run():
            first = len(warnings)
            result = run_stage(name, audio, settings, archive, warnings, **options)
            if execution:
                result["_stage_warnings"] = warnings[first:]
            return result

        def valid(result):
            return isinstance(result, dict) and required <= result.keys()

        result = stage(name, run, validate=valid)
        if execution and name in execution.reused:
            warnings.extend(result.get("_stage_warnings", ()))
        return result
    options = dict(runner=execution.run, gpu_lock=execution.gpu_lock) if execution else {}

    def prepare():
        if not settings.enhanced:
            if execution:
                return prepare_audio(source, work, max_duration=execution.job.duration_limit, runner=execution.run)
            return prepare_audio(source, work)
        from src.audio_enhancement import Enhancement, enhance
        from src.audio_jobs import Limits
        limits = execution.queue.limits if execution else Limits()
        duration_limit = execution.job.duration_limit if execution else limits.duration
        runner = execution.run if execution else None
        before = checksum(source)
        decoded, length = prepare_audio(source, work, max_duration=duration_limit, runner=runner)
        filtered = work / f"audio_{uuid.uuid4().hex}.wav"
        filters = Enhancement(settings.noise_reduction, settings.normalize_volume, settings.remove_hum)
        enhance(decoded, filtered, filters, runner=runner, max_duration=duration_limit,
                reserve=limits.reserve_mib * 1024**2)
        if checksum(source) != before or (execution and before != execution.job.digest):
            raise ValueError("Оригинал изменился во время обработки.")
        if execution and execution.job.suffix == ".mkv":
            decoded.replace(work / "original.wav")
        return filtered, length

    with tempfile.TemporaryDirectory(prefix='rkmm_stage1_', dir=temporary_dir) as temporary:
        work = Path(temporary)
        progress(5, 'Проверка и преобразование аудиодорожки')
        with observe('audio', stage='prepare', device='cpu'):
            audio, duration = execution.pcm(prepare) if execution else prepare()
        measurement.audio(duration)
        progress(15, 'Акустическая диаризация Community-1')
        diar = model_stage('diarization', {'regular', 'exclusive', 'device'})
        progress(50, 'Распознавание речи faster-whisper')
        transcription = model_stage('transcription', {'segments', 'language', 'device', 'compute_type'})
        progress(85, 'Сопоставление слов и говорящих')

        def aligned_dialogue():
            segments = [TranscriptSegment(s['start'], s['end'], s['text'], [Word(**w) for w in s['words']]) for s in transcription['segments']]
            diagnostics = list(transcription.get('diagnostics', []))
            regular, exclusive, speakers = bounded_speakers(diar, duration, diagnostics)
            with observe('audio', stage='alignment', device='cpu'):
                aligned = align(segments, regular, exclusive, settings.merge_gap, settings.min_speaker_coverage, diagnostics)
                details = result_diagnostics(transcription, segments, regular, duration, diagnostics)
            warnings.extend(details.pop('warnings'))
            dialogue = Dialogue(source_name or Path(source).name, transcription['language'], duration,
                datetime.now(timezone.utc).isoformat(), speakers,
                aligned,
                regular, exclusive, overlapping_intervals(regular),
                {'settings': settings.to_dict(), 'diarization_device': diar['device'],
                 'transcription_device': transcription['device'], 'compute_type': transcription['compute_type'],
                 'warnings': warnings, 'manual_edits': False,
                 'processing_artifacts': archive.name if temporary_dir else str(archive),
                 'alignment_revision': ALIGNMENT_REVISION, **details})
            if settings.enhanced:
                dialogue.metadata["enhancement"] = {
                    "revision": 1, "noise_reduction": settings.noise_reduction,
                    "normalize_volume": settings.normalize_volume, "remove_hum": settings.remove_hum,
                    "sample_rate": 16000, "channels": 1, "sha256": checksum(audio)}
            dialogue.metadata['versions'] = {}
            for name in ('pyannote.audio', 'torch', 'torchaudio', 'faster-whisper', 'ctranslate2', 'av'):
                try:
                    dialogue.metadata['versions'][name] = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    dialogue.metadata['versions'][name] = None
            return dialogue.to_dict()

        # Reuse the expensive inference checkpoints but rebuild stale alignment and export.
        def current_alignment(value):
            metadata = value.get('metadata')
            return isinstance(metadata, dict) and metadata.get('alignment_revision') == ALIGNMENT_REVISION

        dialogue = Dialogue.from_dict(stage('alignment', aligned_dialogue, validate=current_alignment))
        progress(95, 'Создание DOCX, TXT и JSON')
        with observe('audio', stage='export', device='cpu'):
            limit = MAX_SESSION_EXPORT if execution or temporary_dir else None
            def export():
                return export_documents(dialogue, output_dir, max_bytes=limit)

            paths = execution.export(export) if execution else export()
        progress(100, 'Обработка завершена')
        return dialogue, paths
