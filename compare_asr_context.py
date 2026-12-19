"""Offline context experiment. Observe installed code; never replace decoding logic."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import importlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

from config import ROOT, INPUTS, OUTPUTS

VAD = OUTPUTS / 'vad_comparison'
SAMPLE = OUTPUTS / 'acceptance'
HUMAN = OUTPUTS / 'second_acceptance/human_reference_20261119.json'
COMMON = dict(language='ru', beam_size=5, vad_filter=True, word_timestamps=True,
              temperature=0.0, no_speech_threshold=0.6, log_prob_threshold=-1.0,
              compression_ratio_threshold=2.4)


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    return value


def save(path, value):
    Path(path).write_text(json.dumps(safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def observed_run(model, module, samples, context):
    """Wrappers call original bound methods once with unchanged arguments/results."""
    windows, vad = [], {}
    original_generate = model.generate_with_fallback
    original_split = model._split_segments_by_timestamps
    original_vad = module.get_speech_timestamps
    code = model.generate_segments.__func__.__code__
    original_trace = sys.gettrace()

    def trace(frame, event, arg):
        if frame.f_code is not code:
            return None
        # Merely observe final seek/reset/skip on every executed line in this function.
        if windows and event == 'line':
            loc = frame.f_locals
            current = windows[-1]
            current['observed_seek_after_frames'] = loc.get('seek')
            current['prompt_reset_since_after'] = loc.get('prompt_reset_since')
            if 'should_skip' in loc:
                current['observed_should_skip'] = bool(loc['should_skip'])
        return trace

    def generate(*args, **kwargs):
        frame = inspect.currentframe().f_back
        loc = frame.f_locals
        if frame.f_code is not code:
            raise RuntimeError('Unexpected generate caller; tracing contract changed.')
        previous = list(loc['previous_tokens'])
        entry = dict(index=len(windows), seek_frames=loc['seek'],
                     start_compact_seconds=loc['time_offset'],
                     size_frames=loc['segment_size'], duration_seconds=loc['segment_duration'],
                     previous_tokens=previous, previous_token_count=len(previous),
                     previous_text=args[2].decode(previous), prompt_tokens=list(args[1]),
                     content_frames=loc['content_frames'])
        windows.append(entry)
        started = time.perf_counter()
        result = original_generate(*args, **kwargs)
        entry.update(generate_seconds=time.perf_counter() - started,
                     generated_tokens=list(result[0].sequences_ids[0]),
                     no_speech_prob=result[0].no_speech_prob, avg_logprob=result[1],
                     temperature=result[2], compression_ratio=result[3])
        return result

    def split(*args, **kwargs):
        result = original_split(*args, **kwargs)
        windows[-1].update(split_seek_after_frames=result[1], single_timestamp_ending=result[2])
        return result

    def speech(*args, **kwargs):
        chunks = original_vad(*args, **kwargs)
        vad['speech_chunks_samples'] = chunks
        return chunks

    model.generate_with_fallback = generate
    model._split_segments_by_timestamps = split
    module.get_speech_timestamps = speech
    started = time.perf_counter()
    try:
        sys.settrace(trace)
        generator, info = model.transcribe(samples.copy(), **COMMON, condition_on_previous_text=context)
        raw = [asdict(s) for s in generator]
    finally:
        sys.settrace(original_trace)
        model.generate_with_fallback = original_generate
        model._split_segments_by_timestamps = original_split
        module.get_speech_timestamps = original_vad
    elapsed = time.perf_counter() - started
    chunks = vad['speech_chunks_samples']
    for window in windows:
        # Exact overlap mapping of an input interval in the concatenated PCM.
        a = window['start_compact_seconds']
        b = a + window['duration_seconds']
        cursor, parts = 0.0, []
        for chunk in chunks:
            duration = (chunk['end'] - chunk['start']) / 16000
            left, right = max(a, cursor), min(b, cursor + duration)
            if right > left:
                parts.append(dict(start=chunk['start'] / 16000 + left - cursor,
                                  end=chunk['start'] / 16000 + right - cursor))
            cursor += duration
        window['input_original_spans'] = parts
    return dict(condition_on_previous_text=context, raw_segments=raw, info=asdict(info),
                vad_observation=vad, decode_windows=windows,
                generator_fully_consumed=True, seconds=elapsed,
                timing_scope='transcribe+VAD+lazy_decode+word_times+observation; excludes model load')


def diagnostics(raw):
    words = [w for s in raw for w in s.get('words') or []]
    repeated = []
    previous = None
    for word in words:
        token = word['word'].strip().lower().strip('.,!?')
        if token and token == previous:
            repeated.append(dict(text=token, start=word['start'], end=word['end']))
        previous = token
    return dict(segment_count=len(raw), word_count=len(words),
                segment_durations=[dict(start=s['start'], end=s['end'], duration=s['end']-s['start'], text=s['text']) for s in raw],
                nonpositive_word_times=[w for w in words if w['end'] <= w['start']],
                short_word_time_candidates=[w for w in words if 0 < w['end']-w['start'] <= .020001],
                adjacent_repetitions_candidates=repeated,
                caveat='Candidates are not confirmed errors. No inference of missing words from gaps alone.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Perform authorized CUDA inference after preflight.')
    parser.add_argument('--resume', type=Path, help='Resume an incomplete experiment, reusing completed raw files.')
    args = parser.parse_args()
    if args.resume:
        folder = args.resume.resolve()
        if folder.parent != (OUTPUTS).resolve() or not folder.name.startswith('context_comparison_'):
            raise ValueError('Resume must name an experiment directly inside project outputs.')
        if not args.run:
            raise ValueError('Resume requires --run.')
    else:
        folder = OUTPUTS / ('context_comparison_' + datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex)
        folder.mkdir(exist_ok=False)
    print('ARTIFACTS:', folder, flush=True)
    protected = [ROOT / p for p in ('app.py', 'cli.py', 'config.py', 'requirements.txt',
                 'requirements-core.txt', 'inputs/dialogue_60s.wav', 'inputs/sample_ru.mp3')]
    protected += sorted((ROOT / 'src').glob('*.py')) + sorted((ROOT / 'tests').glob('*.py'))
    protected += [VAD / 'manifest.json', VAD / 'vad_on_raw.json', SAMPLE / 'report.json',
                  SAMPLE / 'transcription_raw.json', HUMAN]
    manifest = dict(start_utc=datetime.now(timezone.utc).isoformat(), python=sys.executable,
                    python_version=sys.version, completed=False, inference_requested=args.run,
                    hashes_before={str(p): digest(p) for p in protected}, human_reference=str(HUMAN),
                    human_reference_used_for_inference=False,
                    common_kwargs=COMMON, runs_completed=[])
    if args.resume:
        previous = read(folder / 'manifest.json')
        if previous['completed'] or previous['hashes_before'] != manifest['hashes_before']:
            raise ValueError('Cannot resume completed experiment or changed protected inputs.')
        manifest = previous
        manifest.setdefault('resume_events', []).append(dict(time_utc=datetime.now(timezone.utc).isoformat(),
            previous_error=manifest.pop('error', None)))
    manifest['diagnostic_script_sha256'] = digest(__file__)
    save(folder / 'manifest.json', manifest)
    try:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        import numpy as np
        import soundfile as sf
        versions = {p: importlib.metadata.version(p) for p in
                    ('faster-whisper', 'ctranslate2', 'av', 'numpy', 'onnxruntime')}
        manifest['versions'] = versions
        old_manifest = read(VAD / 'manifest.json')
        if versions != old_manifest['versions']:
            raise RuntimeError('Installed versions differ from saved control; review before inference.')
        historical = read(VAD / 'vad_on_raw.json')
        samples, rate = sf.read(INPUTS / 'dialogue_60s.wav', dtype='float32')
        if rate != 16000 or samples.ndim != 1 or len(samples) != 960000:
            raise ValueError('Unexpected dialogue PCM.')
        old_pcm, old_rate = sf.read(old_manifest['old_prepared_path'], dtype='float32')
        if old_rate != rate or not np.array_equal(samples, old_pcm):
            raise RuntimeError('Dialogue PCM is not equivalent to historical control.')
        sample_report = read(SAMPLE / 'report.json')
        sample_raw = read(SAMPLE / 'transcription_raw.json')['_acceptance_evidence']
        sample_pcm, sample_rate = sf.read(sample_report['preflight']['prepared_audio']['path'], dtype='float32')
        if sample_rate != 16000 or sample_pcm.ndim != 1:
            raise ValueError('Unexpected sample prepared PCM.')
        save(folder / 'dialogue_false_historical_raw.json', historical)
        save(folder / 'sample_false_historical_raw.json', sample_raw)
        model_path = Path(old_manifest['model_path'])
        if not (model_path / 'model.bin').is_file():
            raise ValueError('Existing local small snapshot required; no downloads.')
        module_path = Path(importlib.util.find_spec('faster_whisper').origin).parent / 'transcribe.py'
        manifest.update(model_path=str(model_path), model_bin_sha256=digest(model_path / 'model.bin'),
                        installed_transcribe_path=str(module_path), installed_transcribe_sha256=digest(module_path),
                        dialogue_pcm_sha256=sha256(samples.tobytes()).hexdigest(),
                        sample_pcm_sha256=sha256(sample_pcm.tobytes()).hexdigest(),
                        sample_prepared_audio=sample_report['preflight']['prepared_audio'],
                        sample_control_settings=sample_report['settings'],
                        historical_dialogue_control=str(VAD / 'vad_on_raw.json'),
                        historical_sample_control=str(SAMPLE / 'transcription_raw.json'))
        save(folder / 'manifest.json', manifest)
        if not args.run:
            print('PREFLIGHT OK; no model loaded. Use --run for inference.', flush=True)
            return 0
        from src.runtime import configure_cuda_dlls
        configure_cuda_dlls()
        import ctranslate2
        from faster_whisper import WhisperModel
        module = importlib.import_module('faster_whisper.transcribe')
        if 'float16' not in ctranslate2.get_supported_compute_types('cuda'):
            raise RuntimeError('CUDA FP16 unavailable; CPU fallback forbidden.')
        started = time.perf_counter()
        model = WhisperModel(str(model_path), device='cuda', compute_type='float16', num_workers=1, local_files_only=True)
        manifest.update(model_load_seconds=time.perf_counter()-started,
                        device=model.model.device, compute_type=model.model.compute_type,
                        feature_window_frames=model.feature_extractor.nb_max_frames,
                        frame_seconds=model.feature_extractor.time_per_frame, max_token_length=model.max_length)
        if manifest['device'] != 'cuda' or manifest['compute_type'] != 'float16':
            raise RuntimeError('Actual backend differs from requested CUDA FP16.')
        runs = {}
        # One instrumented A is necessary to measure skipped windows/seek decisions,
        # which the archived raw does not record, and verify observation equivalence.
        for name, pcm, context in (('dialogue_false', samples, False), ('dialogue_true', samples, True),
                                   ('sample_true', sample_pcm, True)):
            raw_path = folder / (name + '_raw.json')
            if raw_path.is_file():
                value = read(raw_path)
                if not value['generator_fully_consumed'] or value['condition_on_previous_text'] != context:
                    raise RuntimeError('Saved stage is not complete or has different context option.')
                print('REUSE completed', name, flush=True)
            else:
                print('START', name, flush=True)
                value = observed_run(model, module, pcm, context)
                save(raw_path, value)
                save(folder / (name + '_diagnostics.json'), diagnostics(value['raw_segments']))
                manifest['runs_completed'].append(name)
                save(folder / 'manifest.json', manifest)
            runs[name] = value
            print('DONE', name, 'windows=', len(value['decode_windows']), 'segments=', len(value['raw_segments']), flush=True)
            if name == 'dialogue_false':
                if value['raw_segments'] != historical['raw_segments'] or safe(value['info']) != historical['info']:
                    raise RuntimeError('Instrumented control differs from saved control; stop before True.')
                if value['vad_observation'] != historical['vad_observation']:
                    # Historical observer also saved seconds; compare actual sample chunks.
                    if value['vad_observation']['speech_chunks_samples'] != historical['vad_observation']['speech_chunks_samples']:
                        raise RuntimeError('VAD chunks differ from saved control.')
        a, b = runs['dialogue_false'], runs['dialogue_true']
        ao, bo = safe(a['info']['transcription_options']), safe(b['info']['transcription_options'])
        ao.pop('condition_on_previous_text'); bo.pop('condition_on_previous_text')
        if ao != bo or safe(a['info']['vad_options']) != safe(b['info']['vad_options']) or a['vad_observation'] != b['vad_observation']:
            raise RuntimeError('More than one experimental factor differs.')
        sample_new = runs['sample_true']
        sample_same = sample_new['raw_segments'] == sample_raw['raw_segments']
        sample_no_context = all(w['previous_token_count'] == 0 for w in sample_new['decode_windows'])
        summary = dict(control_reproduced_exactly=True, only_context_option_differs=True,
                       identical_vad_chunks=True, sample_raw_equals_historical_false=sample_same,
                       sample_no_window_received_previous_text=sample_no_context,
                       window_counts={k:len(v['decode_windows']) for k,v in runs.items()},
                       sample_false_note='Reused historical raw; True tracing validates applicability; no duplicate False run.',
                       dialogue_windows=[])
        for left, right in ((0, 16), (26, 31), (39, 46), (49, 55), (55, 60)):
            summary['dialogue_windows'].append(dict(start=left, end=right,
                **{key:[s for s in runs['dialogue_'+key]['raw_segments'] if s['start'] < right and s['end'] > left]
                   for key in ('false','true')}))
        save(folder / 'comparison.json', summary)
        lines = ['# Raw context comparison', '', 'Only condition_on_previous_text differs. Times are model estimates.', '']
        for region in summary['dialogue_windows']:
            lines += [f"## {region['start']}–{region['end']} s", '']
            for key in ('false', 'true'):
                lines += [f'### {key}', '']
                lines += [f"- {s['start']:.3f}–{s['end']:.3f}: {s['text']}" for s in region[key]]
                lines += ['']
        (folder / 'comparison.md').write_text('\n'.join(lines), encoding='utf-8')
        manifest['completed'] = True
    except Exception as exc:
        message = f'{type(exc).__name__}: {exc}'
        token = os.getenv('HF_TOKEN')
        manifest['error'] = message.replace(token, '[hidden]') if token else message
        print(manifest['error'], flush=True)
    finally:
        manifest['hashes_after'] = {str(p): digest(p) for p in protected}
        manifest['protected_files_unchanged'] = manifest['hashes_before'] == manifest['hashes_after']
        save(folder / 'manifest.json', manifest)
    return 0 if manifest['completed'] and manifest['protected_files_unchanged'] else 1


if __name__ == '__main__':
    sys.exit(main())
