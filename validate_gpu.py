"""Technical ML checks on synthetic audio; never a speech quality benchmark.

Run each backend in a separate process with the selected Python interpreter.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

from config import Settings, AI_STORAGE


class RedactedStream:
    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        token = os.getenv('HF_TOKEN')
        return self.stream.write(text.replace(token, '[REDACTED]') if token else text)

    def flush(self):
        self.stream.flush()

    def isatty(self):
        return False


def check_pyannote(device):
    import numpy as np
    import torch
    from huggingface_hub import constants
    from pyannote.audio import Pipeline
    from src.runtime import torch_probe

    probe = torch_probe()
    if device == 'cuda' and not probe['gpu_test']:
        raise RuntimeError('PyTorch CUDA computation failed')
    print('Loading Community-1 into', constants.HF_HUB_CACHE, flush=True)
    pipeline = Pipeline.from_pretrained(
        Settings().diarization_model, token=os.getenv('HF_TOKEN'),
        cache_dir=constants.HF_HUB_CACHE)
    pipeline.to(torch.device(device))
    forwards = {}
    handles = []
    for name, model in [('segmentation', pipeline._segmentation.model),
                        ('embedding', pipeline._embedding.model_)]:
        forwards[name] = {'calls': 0, 'parameter_device': str(next(model.parameters()).device),
                          'output_devices': [], 'finite': True}

        def record(module, inputs, output, key=name):
            item = forwards[key]
            item['calls'] += 1
            if isinstance(output, torch.Tensor):
                item['output_devices'] = sorted(set(item['output_devices'] + [str(output.device)]))
                item['finite'] = item['finite'] and bool(torch.isfinite(output).all())

        handles.append(model.register_forward_hook(record))
    samples = torch.arange(16000 * 12, dtype=torch.float32) / 16000
    waveform = (0.1 * torch.sin(2 * torch.pi * 440 * samples)).unsqueeze(0)
    try:
        with torch.inference_mode():
            print('Running synthetic 12 s tone through diarization', flush=True)
            output = pipeline({'waveform': waveform, 'sample_rate': 16000})
            # No speech may be detected in a tone. Exercise the loaded embedding
            # model explicitly too, without treating it as a detected speaker.
            embedding = pipeline._embedding(waveform[:, :160000].unsqueeze(0))
        if device == 'cuda':
            torch.cuda.synchronize()
        assert np.isfinite(embedding).all()
        for item in forwards.values():
            assert item['calls'] > 0 and item['finite']
            assert any(d.startswith(device) for d in item['output_devices'])
        return {'torch_probe': probe, 'forwards': forwards,
                'regular_turns': len(list(output.speaker_diarization.itertracks())),
                'exclusive_turns': len(list(output.exclusive_speaker_diarization.itertracks())),
                'explicit_embedding_shape': list(embedding.shape),
                'input': '12 s 440 Hz tone; separate 10 s embedding check'}
    finally:
        for handle in handles:
            handle.remove()


def check_asr(device, model_path=None):
    import ctypes
    import numpy as np
    from src.runtime import configure_cuda_dlls

    configure_cuda_dlls()
    dlls = {}
    if device == 'cuda' and os.name == 'nt':
        for name in ('cublas64_12.dll', 'cublasLt64_12.dll', 'cudnn64_9.dll', 'cudart64_12.dll'):
            ctypes.WinDLL(name)
            dlls[name] = 'loaded'
    import ctranslate2
    from faster_whisper import WhisperModel
    samples = np.arange(32000, dtype=np.float32) / 16000
    waveform = (0.1 * np.sin(2 * np.pi * 440 * samples)).astype(np.float32)
    compute = 'float16' if device == 'cuda' else 'int8'
    model = WhisperModel(model_path or 'tiny', device=device, compute_type=compute,
                         local_files_only=bool(model_path))
    segments, info = model.transcribe(waveform, language='ru', vad_filter=False,
                                      word_timestamps=True, beam_size=5)
    # Explicit device prevents fallback. Materialize the lazy decoder.
    segments = list(segments)
    result = {'device': model.model.device, 'compute_type': model.model.compute_type,
              'segments': len(segments), 'language': info.language}
    assert result['device'] == device
    return {'dlls': dlls, 'compute_types': sorted(ctranslate2.get_supported_compute_types(device)),
            'result': result, 'model_path': str(model_path or 'tiny'),
            'input': '2 s 440 Hz tone, VAD disabled, generator fully consumed; waveform in RAM'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend', choices=['pyannote', 'asr'])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--model-path', help='Existing local Whisper model; no downloads')
    args = parser.parse_args()
    report = {'time': datetime.now(timezone.utc).isoformat(), 'python': sys.executable,
              'backend': args.backend, 'device': args.device, 'quality_test': False,
              'token_present': bool(os.getenv('HF_TOKEN')),
              'paths': {k: os.getenv(k) for k in ['HF_HOME', 'TORCH_HOME', 'TEMP', 'TMP']},
              'versions': {p: importlib.metadata.version(p) for p in
                           ['torch', 'torchaudio', 'pyannote.audio', 'faster-whisper', 'ctranslate2', 'av']}}
    start = time.monotonic()
    with redirect_stdout(RedactedStream(sys.stdout)), redirect_stderr(RedactedStream(sys.stderr)):
        try:
            report['details'] = (check_pyannote(args.device) if args.backend == 'pyannote'
                                 else check_asr(args.device, args.model_path))
            report['success'] = True
        except Exception as exc:
            report['success'] = False
            report['error'] = f'{type(exc).__name__}: {exc}'
        report['seconds'] = round(time.monotonic() - start, 2)
        content = json.dumps(report, ensure_ascii=False, indent=2)
        token = os.getenv('HF_TOKEN')
        if token:
            content = content.replace(token, '[REDACTED]')
        target = AI_STORAGE / f'gpu_validation_{args.backend}_{args.device}.json'
        target.parent.mkdir(exist_ok=True)
        target.write_text(content, encoding='utf-8')
        print(content, flush=True)
    return 0 if report['success'] else 1


if __name__ == '__main__':
    sys.exit(main())
