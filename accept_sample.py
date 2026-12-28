"""Diagnostics around the existing pipeline; no substitute ML outputs or CPU fallback.

Default: read/decode the source only. --run: real CUDA pipeline (normal PowerShell).
Every invocation creates a new outputs/acceptance_* directory.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from config import ROOT, Settings, INPUTS, OUTPUTS


def clean(value):
    text = str(value)
    token = os.getenv('HF_TOKEN')
    return text.replace(token, '[REDACTED]') if token else text


def save(path, value):
    path.write_text(clean(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight(source, folder):
    import numpy as np
    import soundfile as sf
    from src.audio_processor import ffmpeg_path, prepare_audio
    start = time.perf_counter()
    command = [ffmpeg_path(), '-nostdin', '-hide_banner', '-xerror', '-i', str(source),
               '-map', '0:a:0', '-vn', '-f', 'null', '-']
    done = subprocess.run(command, capture_output=True, timeout=3600)
    (folder / 'ffmpeg_decode.log').write_text(clean(done.stderr.decode('utf-8', errors='replace')), encoding='utf-8')
    if done.returncode:
        raise RuntimeError(f'FFmpeg full decode failed, exit={done.returncode}; see ffmpeg_decode.log')
    # This WAV is an explicit diagnostic artifact under outputs, not an ML cache/temp file.
    normalized, normalized_duration = prepare_audio(source, folder)
    normalized_info = sf.info(normalized)
    samples, rate = sf.read(source, dtype='float32', always_2d=True)
    mono = samples.mean(axis=1)
    width = max(1, round(rate * 0.02))
    blocks = [mono[i:i + width] for i in range(0, len(mono), width)]
    rms = np.array([np.sqrt(np.mean(b.astype('float64') ** 2)) for b in blocks])
    result = {'bytes': source.stat().st_size, 'sha256': sha(source),
              'format': sf.info(source).format, 'subtype': sf.info(source).subtype,
              'sample_rate': rate, 'channels': samples.shape[1], 'decoded_frames': len(samples),
              'duration_seconds': len(samples) / rate, 'peak': float(np.abs(samples).max()),
              'rms': float(np.sqrt(np.mean(samples.astype('float64') ** 2))),
              'fraction_samples_abs_ge_0_999': float((np.abs(samples) >= 0.999).mean()),
              'fraction_20ms_blocks_below_minus40dBFS': float((rms < 0.01).mean()),
              'fraction_20ms_blocks_below_minus50dBFS': float((rms < 0.00316227766).mean()),
              'ffmpeg_decode_exit_code': done.returncode,
              'prepared_audio': {'path': str(normalized), 'sample_rate': normalized_info.samplerate,
                                 'channels': normalized_info.channels, 'subtype': normalized_info.subtype,
                                 'duration_seconds': normalized_duration},
              'seconds': time.perf_counter() - start,
              'listening': 'NOT PERFORMED: numeric energy is not evidence of speech, music or speaker count'}
    save(folder / 'preflight.json', result)
    return result


def worker(stage, audio, settings_path, result_path):
    """Observe real model calls; original diarize/transcribe functions do the work."""
    settings = Settings(**json.loads(Path(settings_path).read_text(encoding='utf-8')))
    evidence = {'timings': {}}
    timings = evidence['timings']
    worker_start = time.perf_counter()
    if stage == 'diarization':
        start = time.perf_counter()
        import torch
        from pyannote.audio import Pipeline
        timings['imports_seconds'] = time.perf_counter() - start
        start = time.perf_counter()
        torch.cuda.init()
        torch.cuda.synchronize()
        timings['explicit_cuda_init_seconds'] = time.perf_counter() - start
        import src.runtime as runtime
        probe = runtime.torch_probe

        def timed_probe():
            start = time.perf_counter()
            result = probe()
            timings['torch_probe_seconds'] = time.perf_counter() - start
            return result
        runtime.torch_probe = timed_probe
        original = Pipeline.from_pretrained

        def load(*args, **kwargs):
            start = time.perf_counter()
            pipeline = original(*args, **kwargs)
            timings['from_pretrained_cache_network_deserialize_seconds'] = time.perf_counter() - start
            original_to = pipeline.to

            def timed_to(*args, **kwargs):
                start = time.perf_counter()
                result = original_to(*args, **kwargs)
                torch.cuda.synchronize()
                timings['model_to_cuda_seconds'] = time.perf_counter() - start
                return result
            pipeline.to = timed_to
            pipeline_class = type(pipeline)
            original_call = pipeline_class.__call__

            def timed_call(self, *args, **kwargs):
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = original_call(self, *args, **kwargs)
                torch.cuda.synchronize()
                timings['pipeline_inference_including_cpu_clustering_seconds'] = time.perf_counter() - start
                return result
            pipeline_class.__call__ = timed_call
            for name, module in [('segmentation', pipeline._segmentation.model),
                                 ('embedding', pipeline._embedding.model_)]:
                entry = {'forward_calls': 0, 'parameter_devices': [], 'parameter_dtypes': [],
                         'output_devices': [], 'output_dtypes': []}
                evidence[name] = entry

                def hook(model, inputs, output, entry=entry):
                    entry['forward_calls'] += 1
                    entry['parameter_devices'] = sorted({str(p.device) for p in model.parameters()})
                    entry['parameter_dtypes'] = sorted({str(p.dtype) for p in model.parameters()})
                    tensors = []

                    def collect(value):
                        if torch.is_tensor(value):
                            tensors.append(value)
                        elif isinstance(value, (tuple, list)):
                            for item in value:
                                collect(item)
                        elif isinstance(value, dict):
                            for item in value.values():
                                collect(item)
                    collect(output)
                    entry['output_devices'] = sorted(set(entry['output_devices']) | {str(t.device) for t in tensors})
                    entry['output_dtypes'] = sorted(set(entry['output_dtypes']) | {str(t.dtype) for t in tensors})
                module.register_forward_hook(hook)
            return pipeline

        Pipeline.from_pretrained = staticmethod(load)
        from src.diarization import diarize
        result = diarize(audio, settings, 'cuda')
        torch.cuda.synchronize()
    else:
        start = time.perf_counter()
        import faster_whisper
        timings['faster_whisper_import_seconds'] = time.perf_counter() - start
        original = faster_whisper.WhisperModel

        class ObservedWhisper(original):
            def __init__(self, *args, **kwargs):
                start = time.perf_counter()
                super().__init__(*args, **kwargs)
                timings['whisper_constructor_cache_network_ct2_cuda_init_seconds'] = time.perf_counter() - start

            def transcribe(self, *args, **kwargs):
                evidence.update(device=self.model.device, compute_type=self.model.compute_type,
                                word_timestamps=kwargs.get('word_timestamps'), vad_filter=kwargs.get('vad_filter'))
                start = time.perf_counter()
                segments, info = super().transcribe(*args, **kwargs)
                timings['transcribe_setup_vad_features_seconds'] = time.perf_counter() - start
                evidence['duration_after_vad'] = info.duration_after_vad

                def consume():
                    evidence['raw_segments'] = []
                    iterator = iter(segments)
                    timings['lazy_decode_and_word_alignment_seconds'] = 0.0
                    while True:
                        start = time.perf_counter()
                        try:
                            segment = next(iterator)
                        except StopIteration:
                            timings['lazy_decode_and_word_alignment_seconds'] += time.perf_counter() - start
                            break
                        timings['lazy_decode_and_word_alignment_seconds'] += time.perf_counter() - start
                        evidence['raw_segments'].append(asdict(segment))
                        yield segment
                    evidence['generator_fully_consumed'] = True
                return consume(), info

        faster_whisper.WhisperModel = ObservedWhisper
        from src.transcription import transcribe
        result = transcribe(audio, settings, 'cuda')
    timings['worker_observed_seconds'] = time.perf_counter() - worker_start
    result['_acceptance_evidence'] = evidence
    save(Path(result_path), result)


def inspect_dialogue(dialogue, paths, raw):
    from docx import Document
    from src.models import Dialogue
    from src.document_export import plain_text
    from src.alignment import assign
    saved = Dialogue.from_dict(json.loads(paths['json'].read_text(encoding='utf-8')))
    text = paths['txt'].read_text(encoding='utf-8')
    docx_text = '\n'.join(p.text for p in Document(paths['docx']).paragraphs)
    ids = []
    for segment in saved.segments:
        if segment.speaker is None:
            ids.append(None)  # Unknown speech must not bridge a returning-speaker pattern.
        elif not ids or ids[-1] != segment.speaker:
            ids.append(segment.speaker)
    duration = saved.duration
    rows = []
    for segment in saved.segments:
        segment_tracks = None if segment.words else saved.diarization + saved.exclusive_diarization
        items = [type('Interval', (), w)() for w in segment.words] if segment.words else [segment]
        rows.append({'start': segment.start, 'end': segment.end, 'speaker': segment.speaker,
                     'text': segment.text, 'uncertain': segment.uncertain,
                     'assignment_reproduced': all(assign(w, saved.exclusive_diarization or saved.diarization,
                         dialogue.metadata['settings']['min_speaker_coverage'], segment_tracks=segment_tracks)
                         == (segment.speaker, segment.uncertain) for w in items),
                     'within_duration': 0 <= segment.start < segment.end <= duration,
                     'words_within_segment': all(segment.start <= w['start'] < w['end'] <= segment.end for w in segment.words)})
    asr = raw['transcription']['segments']
    diar_evidence = raw['diarization']['_acceptance_evidence']
    asr_evidence = raw['transcription']['_acceptance_evidence']
    return {'speaker_count': len(saved.speakers),
            'requested_num_speakers': dialogue.metadata['settings']['num_speakers'],
            'speaker_count_forced_2': len(saved.speakers) if dialogue.metadata['settings']['num_speakers'] == 2 else None,
            'regular_turns': len(saved.diarization),
            'pyannote_cuda_forwards_confirmed': all(
                diar_evidence.get(k, {}).get('forward_calls', 0) > 0
                and diar_evidence[k]['output_devices']
                and all(d.startswith('cuda') for d in diar_evidence[k]['output_devices'])
                and all(d.startswith('cuda') for d in diar_evidence[k]['parameter_devices'])
                for k in ['segmentation', 'embedding']),
            'whisper_cuda_inference_confirmed': bool(asr_evidence.get('device') == 'cuda'
                and asr_evidence.get('generator_fully_consumed')
                and asr_evidence.get('duration_after_vad', 0) > 0
                and asr_evidence.get('raw_segments')),
            'exclusive_turns': len(saved.exclusive_diarization), 'overlaps': saved.overlaps,
            'regular_equals_exclusive': saved.diarization == saved.exclusive_diarization,
            'segments': rows, 'segment_count': len(rows),
            'unknown_or_uncertain': sum(s.speaker is None or s.uncertain for s in saved.segments),
            'chronological': all(a.start <= b.start for a, b in zip(saved.segments, saved.segments[1:])),
            'raw_empty_asr_segments': sum(not s['text'].strip() for s in raw['transcription']['_acceptance_evidence'].get('raw_segments', [])),
            'adjacent_repeated_asr_text': [i for i in range(1, len(asr)) if asr[i]['text'].strip().casefold() == asr[i-1]['text'].strip().casefold()],
            'model_ABA_pattern_only': any(a is not None and b is not None and a == c and a != b for a, b, c in zip(ids, ids[1:], ids[2:])),
            'audible_ABA_verified': False, 'reference_metrics': 'WER/CER/DER not measured; no reference',
            'json_roundtrip': saved.to_dict() == dialogue.to_dict(),
            'txt_matches_json': text == plain_text(saved), 'docx_matches_txt': docx_text == '\n'.join(text.splitlines()),
            'exports': {k: {'path': str(v), 'bytes': v.stat().st_size, 'sha256': sha(v)} for k, v in paths.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=INPUTS / 'sample_ru.mp3')
    parser.add_argument('--run', action='store_true', help='Real CUDA inference; requires writable model caches and temporary storage')
    parser.add_argument('--num-speakers', type=int, default=2, help='0: automatic, default: forced 2')
    args = parser.parse_args()
    folder = OUTPUTS / ('acceptance_' + datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex)
    folder.mkdir(parents=True, exist_ok=False)
    source = args.source.resolve()
    report = {'time_utc': datetime.now(timezone.utc).isoformat(), 'python': sys.executable,
              'source': str(source), 'settings': Settings(model='small', device='cuda', num_speakers=args.num_speakers or None).to_dict(),
              'versions': {k: importlib.metadata.version(k) for k in ['torch', 'torchaudio', 'pyannote.audio', 'faster-whisper', 'ctranslate2', 'av']},
              'paths': {k: os.getenv(k) for k in ['HF_HOME', 'HF_HUB_CACHE', 'TORCH_HOME', 'TEMP', 'TMP', 'TMPDIR']},
              'pipeline_completed': False, 'acceptance_passed': False, 'stages': {}}
    before = sha(source)
    try:
        report['preflight'] = preflight(source, folder)
        if not args.run:
            report['status'] = 'preflight_only; no ML run'
            return 0
        import src.pipeline as pipeline
        raw = {}

        def stage(name, audio, settings, work, warnings):
            settings_path = work / 'settings.json'
            save(settings_path, settings.to_dict())
            result_path = work / (name + '_cuda.json')
            command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--worker', name,
                       str(audio), str(settings_path), str(result_path)]
            start = time.perf_counter()
            done = subprocess.run(command, cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING='utf-8'),
                                  capture_output=True, timeout=14400)
            report['stages'][name] = {'seconds': time.perf_counter() - start, 'exit_code': done.returncode}
            (folder / (name + '.log')).write_text(clean((done.stdout + done.stderr).decode('utf-8', errors='replace')), encoding='utf-8')
            save(folder / 'report.json', report)
            if done.returncode or not result_path.is_file():
                raise RuntimeError(f'{name}/cuda failed, exit={done.returncode}; see {name}.log. No CPU fallback.')
            result = json.loads(result_path.read_text(encoding='utf-8'))
            raw[name] = result
            save(folder / (name + '_raw.json'), result)
            return result

        pipeline.run_stage = stage
        start = time.perf_counter()
        progress_times = []

        def progress(percent, message):
            progress_times.append({'percent': percent, 'message': message, 'elapsed_seconds': time.perf_counter() - start})
            print(f'{percent}% {message}', flush=True)
        dialogue, paths = pipeline.process_recording(source, Settings(**report['settings']), progress)
        report.update(pipeline_completed=True, total_pipeline_seconds=time.perf_counter() - start,
                      progress=progress_times, metadata=dialogue.metadata,
                      checks=inspect_dialogue(dialogue, paths, raw),
                      status='technical pipeline completed; listening and quality acceptance still required')
        save(folder / 'manual_review.json', {
            'listened_to_original': False, 'actual_distinct_voices': None,
            'audible_ABA': None, 'speech_or_music_or_noise': None,
            'missed_speech': None, 'hallucinations': None, 'reference_transcript': None,
            'segments': [dict(row, voice_correct=None, text_correct=None, timing_correct=None)
                         for row in report['checks']['segments']]})
        return 0
    except Exception as exc:
        report['status'] = 'incomplete'
        report['error'] = clean(f'{type(exc).__name__}: {exc}')
        return 1
    finally:
        report['source_unchanged'] = source.is_file() and sha(source) == before
        save(folder / 'report.json', report)
        print(clean(json.dumps(report, ensure_ascii=False, indent=2)), flush=True)
        print(f'REPORT: {folder / "report.json"}', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        try:
            worker(*sys.argv[2:])
        except Exception as exc:
            print(clean(f'{type(exc).__name__}: {exc}'), file=sys.stderr)
            sys.exit(1)
    else:
        sys.exit(main())
