import os
from src.models import Turn


def diarize(audio_path, settings, device):
    import torch
    import soundfile as sf
    from src.runtime import torch_probe
    if device == 'cuda' and not torch_probe()['gpu_test']:
        raise RuntimeError('PyTorch не прошёл практический тест CUDA.')
    from pyannote.audio import Pipeline
    from pyannote.audio.pipelines import SpeakerDiarization
    pipeline = Pipeline.from_pretrained(settings.diarization_model, token=os.getenv('HF_TOKEN') or None)
    if pipeline is None:
        raise RuntimeError('Нет доступа к Community-1. Примите условия модели и задайте HF_TOKEN в .env.')
    if not isinstance(pipeline, SpeakerDiarization):
        raise RuntimeError('Поддерживается только локальный конвейер SpeakerDiarization.')
    pipeline.to(torch.device(device))
    # Avoid torchcodec/FFmpeg DLL issues: supply decoded waveform directly.
    samples, rate = sf.read(audio_path, dtype='float32', always_2d=True)
    waveform = torch.from_numpy(samples.T.copy())
    kwargs = {} if settings.num_speakers is None else {'num_speakers': settings.num_speakers}
    with torch.inference_mode():
        output = pipeline({'waveform': waveform, 'sample_rate': rate}, **kwargs)
    def turns(annotation):
        return [Turn(float(t.start), float(t.end), str(s))
                for t, _, s in annotation.itertracks(yield_label=True) if t.end > t.start]
    from dataclasses import asdict
    return {'regular': [asdict(t) for t in turns(output.speaker_diarization)],
            'exclusive': [asdict(t) for t in turns(output.exclusive_speaker_diarization)], 'device': device}
