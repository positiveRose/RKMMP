"""One offline CUDA small experiment, VAD on/off; no alignment or human prompts."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

from config import ROOT, INPUTS, OUTPUTS

SAVED = OUTPUTS / 'second_run'
WINDOWS = [(26, 31), (39, 46), (49, 55)]


def safe_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    return value


def save(path, value):
    path.write_text(json.dumps(safe_json(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def window_rows(segments, start, end):
    return [{'start': s['start'], 'end': s['end'], 'text': s['text'],
             'words': s.get('words')} for s in segments if s['start'] < end and s['end'] > start]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=INPUTS / 'dialogue_60s.wav')
    parser.add_argument('--model-path', type=Path)
    args = parser.parse_args()
    folder = OUTPUTS / ('vad_comparison_' + datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex)
    folder.mkdir(parents=True, exist_ok=False)
    print('ARTIFACTS:', folder, flush=True)
    watched = [args.source, SAVED / 'transcription_raw.json', SAVED / 'transcription_settings.json',
               ROOT / 'app.py', ROOT / 'config.py', ROOT / 'cli.py', *sorted((ROOT / 'src').glob('*.py'))]
    before = {str(p): digest(p) for p in watched}
    manifest = {'time_utc': datetime.now(timezone.utc).isoformat(), 'python': sys.executable,
                'python_version': sys.version, 'source': str(args.source.resolve()),
                'hashes_before': before, 'completed': False,
                'versions': {p: importlib.metadata.version(p) for p in ('faster-whisper', 'ctranslate2', 'av', 'numpy', 'onnxruntime')}}
    save(folder / 'manifest.json', manifest)
    try:
        # Process-local offline mode. No downloads and no CPU/compute fallback.
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        import numpy as np
        import soundfile as sf
        samples, rate = sf.read(args.source, dtype='float32')
        if rate != 16000 or samples.ndim != 1 or len(samples) != 960000:
            raise ValueError('Expected unchanged 60-second mono 16-kHz acceptance recording.')
        manifest['duration'] = len(samples) / rate
        old_report = json.loads((SAVED / 'auto/report.json').read_text(encoding='utf-8'))
        prepared = Path(old_report['preflight']['prepared_audio']['path'])
        manifest['old_prepared_path'] = str(prepared)
        if prepared.is_file():
            old_samples, old_rate = sf.read(prepared, dtype='float32')
            manifest['original_pcm_equals_previous_prepared_pcm'] = old_rate == rate and np.array_equal(samples, old_samples)
            if not manifest['original_pcm_equals_previous_prepared_pcm']:
                raise ValueError('Original PCM differs from previous prepared audio; investigate before comparison.')
        else:
            manifest['original_pcm_equals_previous_prepared_pcm'] = None
        snapshots = Path(os.environ['HF_HOME']) / 'hub/models--Systran--faster-whisper-small/snapshots'
        models = sorted(p for p in snapshots.glob('*') if (p / 'model.bin').is_file())
        model_path = args.model_path or (models[0] if len(models) == 1 else None)
        if model_path is None or not (model_path / 'model.bin').is_file():
            raise ValueError('Specify one existing local small snapshot with --model-path; downloads forbidden.')
        from src.runtime import configure_cuda_dlls
        configure_cuda_dlls()
        import ctranslate2
        from faster_whisper import WhisperModel
        module = importlib.import_module('faster_whisper.transcribe')
        if 'float16' not in ctranslate2.get_supported_compute_types('cuda'):
            raise RuntimeError('CUDA FP16 unavailable; CPU fallback forbidden for this comparison.')
        print('Loading cached small CUDA FP16', flush=True)
        model = WhisperModel(str(model_path), device='cuda', compute_type='float16', num_workers=1, local_files_only=True)
        manifest.update(model_path=str(model_path), device=model.model.device, compute_type=model.model.compute_type)
        if manifest['device'] != 'cuda' or manifest['compute_type'] != 'float16':
            raise RuntimeError('Actual device/compute type differs from experiment requirements.')
        previous = json.loads((SAVED / 'transcription_settings.json').read_text(encoding='utf-8'))
        if previous['model'] != 'small' or previous['language'] != 'ru':
            raise ValueError('Historical settings are not small/ru.')
        common = {k: previous[k] for k in ('language', 'beam_size', 'condition_on_previous_text',
                  'no_speech_threshold', 'log_prob_threshold', 'compression_ratio_threshold')}
        common.update(word_timestamps=True, temperature=0.0)
        manifest['common_transcribe_kwargs'] = common
        save(folder / 'manifest.json', manifest)
        original_vad = module.get_speech_timestamps
        runs = {}
        for enabled in (True, False):
            mode = 'vad_on' if enabled else 'vad_off'
            observation = {}
            def observed_vad(*call_args, **call_kwargs):
                chunks = original_vad(*call_args, **call_kwargs)
                observation['speech_chunks_samples'] = chunks
                observation['speech_chunks_seconds'] = [{'start': c['start'] / rate, 'end': c['end'] / rate} for c in chunks]
                return chunks
            print('START', mode, flush=True)
            started = time.perf_counter()
            module.get_speech_timestamps = observed_vad
            try:
                generator, info = model.transcribe(samples.copy(), **common, vad_filter=enabled)
                raw = [asdict(segment) for segment in generator]
            finally:
                module.get_speech_timestamps = original_vad
            runs[mode] = {'vad_filter': enabled, 'raw_segments': raw,
                          'generator_fully_consumed': True, 'seconds': time.perf_counter() - started,
                          'info': asdict(info), 'vad_observation': observation}
            save(folder / f'{mode}_raw.json', runs[mode])
            print('DONE', mode, 'segments=', len(raw), 'duration_after_vad=', info.duration_after_vad, flush=True)
        if runs['vad_on']['info']['transcription_options'] != runs['vad_off']['info']['transcription_options']:
            raise RuntimeError('Decoder options differ; comparison is not controlled.')
        historical = json.loads((SAVED / 'transcription_raw.json').read_text(encoding='utf-8'))['_acceptance_evidence']['raw_segments']
        compare = {'decoder_options_identical': True,
                   'new_vad_on_raw_equals_historical_raw': runs['vad_on']['raw_segments'] == historical,
                   'windows': []}
        for start, end in WINDOWS:
            compare['windows'].append({'start': start, 'end': end, 'historical': window_rows(historical, start, end),
                **{mode: window_rows(value['raw_segments'], start, end) for mode, value in runs.items()}})
        save(folder / 'comparison.json', compare)
        lines = ['# Raw ASR comparison (no alignment)', '', 'Only vad_filter differs. Word/segment times are model estimates.', '']
        for item in compare['windows']:
            lines.append(f"## {item['start']}–{item['end']} s")
            for mode in ('historical', 'vad_on', 'vad_off'):
                lines.extend(['', f'### {mode}', ''])
                lines.extend(f"- {s['start']:.3f}–{s['end']:.3f}: {s['text']}" for s in item[mode])
        (folder / 'comparison.md').write_text('\n'.join(lines), encoding='utf-8')
        manifest['completed'] = True
        manifest['decoder_options_identical'] = True
        manifest['new_vad_on_raw_equals_historical_raw'] = compare['new_vad_on_raw_equals_historical_raw']
    except Exception as exc:
        message = f'{type(exc).__name__}: {exc}'
        token = os.getenv('HF_TOKEN')
        manifest['error'] = message.replace(token, '[скрыто]') if token else message
        print(manifest['error'], flush=True)
    finally:
        manifest['hashes_after'] = {str(p): digest(p) for p in watched}
        manifest['sources_and_production_code_unchanged'] = manifest['hashes_before'] == manifest['hashes_after']
        save(folder / 'manifest.json', manifest)
    return 0 if manifest['completed'] and manifest['sources_and_production_code_unchanged'] else 1


if __name__ == '__main__':
    sys.exit(main())
