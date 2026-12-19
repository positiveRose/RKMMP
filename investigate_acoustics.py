"""Read-only model-cache diagnostics; never uses reference text to assign speakers.

One instrumented baseline and one 250 ms leading-silence perturbation. Outputs
are diagnostic artifacts, not accepted transcripts. Requires existing offline cache.
"""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import traceback
import uuid
from importlib.metadata import version

from config import Settings, OUTPUTS


def cosine_matrix(vectors):
    import numpy as np
    vectors = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(vectors, axis=1)
    valid = np.isfinite(vectors).all(axis=1) & (norms > 0)
    result = np.full((len(vectors), len(vectors)), np.nan)
    normalized = vectors[valid] / norms[valid, None]
    result[np.ix_(valid, valid)] = np.clip(normalized @ normalized.T, -1., 1.)
    return result


def finite_json(value):
    import numpy as np
    if isinstance(value, np.ndarray):
        return finite_json(value.tolist())
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def active_runs(active, window, offset=0., limit=float('inf')):
    """Frame support is approximate model timing, never human ground truth."""
    import numpy as np
    edges = np.diff(np.r_[False, active, False].astype(int))
    runs = []
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        a = max(0., window[int(start)].middle - window.step / 2 + offset)
        b = min(limit, window[int(end - 1)].middle + window.step / 2 + offset)
        if b > a:
            runs.append([a, b])
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    destination = OUTPUTS / f'acoustics_{stamp}_{uuid.uuid4().hex}'
    destination.mkdir(parents=True)
    report = {'time_utc': datetime.now(timezone.utc).isoformat(),
              'source': str(args.source.resolve()), 'completed': False,
              'reference_used_for_inference': False,
              'purpose': 'segmentation/embedding/clustering diagnosis; no acceptance claim'}

    def checkpoint(stage):
        report['stage'] = stage
        (destination / 'report.json').write_text(json.dumps(finite_json(report), ensure_ascii=False,
                                                          indent=2, allow_nan=False), encoding='utf-8')
        print(stage, flush=True)

    try:
        # No network, downloads, cache relocation or package installation.
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
        os.environ['PYANNOTE_METRICS_ENABLED'] = '0'
        import sys
        import tempfile
        if os.name == 'nt':
            tempfile.tempdir = os.environ['TEMP']
        checkpoint('import_numpy_soundfile_torch')
        import numpy as np
        import soundfile as sf
        import torch
        checkpoint('import_pyannote')
        from pyannote.audio import Pipeline
        from unittest.mock import patch
        from src.audio_processor import prepare_audio

        report.update(python=sys.version, executable=sys.executable,
                      torch=torch.__version__, cuda_build=torch.version.cuda,
                      versions={name: version(name) for name in ('pyannote.audio', 'faster-whisper', 'ctranslate2')},
                      source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest())
        audio, duration = prepare_audio(args.source, destination)
        samples, rate = sf.read(audio, dtype='float32')
        report.update(duration=duration, prepared_audio=str(audio))
        checkpoint('load_existing_offline_model')
        pipeline = Pipeline.from_pretrained(Settings().diarization_model,
                                            token=os.getenv('HF_TOKEN') or None)
        pipeline.to(torch.device('cuda'))
        report.update(parameters=pipeline.parameters(instantiated=True),
                      clustering=type(pipeline.clustering).__name__,
                      powerset=pipeline._segmentation.model.specifications.powerset,
                      segmentation_duration=pipeline._segmentation.duration,
                      embedding_min_samples=pipeline._embedding.min_num_samples,
                      embedding_sample_rate=pipeline._embedding.sample_rate)
        original_clustering = type(pipeline.clustering).__call__
        captures = {}

        def clustering(instance, *a, **kw):
            output = original_clustering(instance, *a, **kw)
            filtered, chunks, speakers = instance.filter_embeddings(
                kw['embeddings'], segmentations=kw['segmentations'])
            captures.update(hard=output[0].copy(), soft=output[1].copy(),
                            centroids=output[2].copy(), filtered=filtered,
                            chunks=chunks, speakers=speakers)
            return output

        trials = []
        for padding in (0., .25):
            checkpoint(f'inference_padding_{padding}')
            captured = {}

            def hook(name, artifact, **kw):
                if artifact is not None and 'completed' not in kw:
                    captured[name] = artifact

            signal = np.pad(samples, (round(padding * rate), 0))
            with torch.inference_mode(), patch.object(type(pipeline.clustering), '__call__', clustering):
                output = pipeline({'waveform': torch.from_numpy(signal[None].copy()),
                                   'sample_rate': rate}, num_speakers=2, hook=hook)
            segmentation = captured['segmentation']
            embeddings = captured['embeddings']
            local = []
            for i, (chunk, values) in enumerate(segmentation):
                for speaker in range(values.shape[1]):
                    runs = active_runs(values[:, speaker] > .5,
                                       pipeline._segmentation.model.receptive_field,
                                       chunk.start - padding, duration)
                    if runs:
                        local.append({'chunk': i, 'local_speaker': speaker, 'runs': runs,
                                      'cluster': int(captures['hard'][i, speaker])})
            np.savez_compressed(destination / f'intermediates_{padding:.2f}.npz',
                                segmentation=segmentation.data, embeddings=embeddings,
                                **captures)
            trial = {'leading_silence': padding, 'local_runs': local,
                     'segmentation_shape': list(segmentation.data.shape),
                     'filtered_embedding_indices': list(zip(captures['chunks'].tolist(),
                                                            captures['speakers'].tolist())),
                     'filtered_cosine': cosine_matrix(captures['filtered']),
                     'hard_clusters': captures['hard'],
                     'output': [{'start': max(0., t.start-padding),
                                 'end': min(duration, t.end-padding), 'speaker': s}
                                for t, _, s in output.speaker_diarization.itertracks(yield_label=True)
                                if t.end > padding and t.start < duration+padding]}
            trials.append(trial)
            if padding == 0:
                count = captured['speaker_counting']
                speech_runs = active_runs(count.data[:, 0] > 0, count.sliding_window, limit=duration)
                probes, vectors = [], []
                for index, (a, b) in enumerate(speech_runs):
                    for delta in (-.05, 0., .05):
                        start, end = max(0., a+delta), min(duration, b+delta)
                        waveform = torch.from_numpy(samples[round(start*rate):round(end*rate)].copy())[None, None]
                        with torch.inference_mode():
                            embedding = pipeline._embedding(waveform)[0]
                        probes.append({'speech_run': index, 'boundary_shift': delta,
                                       'start': start, 'end': end,
                                       'finite_embedding': bool(np.isfinite(embedding).all())})
                        vectors.append(embedding)
                report.update(speech_probes=probes, speech_probe_cosine=cosine_matrix(vectors),
                              probe_limitation='Speech runs are model estimates, not speaker turns; short/mixed runs cannot establish speaker identity.')
        report.update(trials=trials, completed=True)
    except Exception as exc:
        # Avoid exception messages that could contain credentials or request URLs.
        report.update(error_type=type(exc).__name__,
                      error_locations=[{'file': Path(f.filename).name, 'line': f.lineno,
                                        'function': f.name} for f in traceback.extract_tb(exc.__traceback__)])
    finally:
        (destination / 'report.json').write_text(json.dumps(finite_json(report), ensure_ascii=False,
                                                          indent=2, allow_nan=False), encoding='utf-8')
        print(destination / 'report.json', flush=True)
    return 0 if report['completed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
