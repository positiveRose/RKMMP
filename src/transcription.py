from dataclasses import asdict, is_dataclass
import math
from src.models import TranscriptSegment, Word, invalid_word_order, word_text_parts


def finite_number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def json_evidence(value):
    """Keep malformed model values readable without writing non-standard NaN JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: json_evidence(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_evidence(v) for v in value]
    return value


def transcribe(audio_path, settings, device):
    import soundfile as sf
    samples, rate = sf.read(audio_path, dtype='float32')
    if rate != 16000 or samples.ndim != 1:
        raise ValueError('Транскрибация принимает подготовленный mono WAV 16 кГц.')
    duration = len(samples) / rate
    if not samples.any():
        return {'segments': [], 'language': settings.language or 'und', 'device': 'not_used',
                'compute_type': 'not_used', 'skipped': 'digital_silence'}
    from src.runtime import configure_cuda_dlls
    configure_cuda_dlls()
    import ctranslate2
    from faster_whisper import WhisperModel
    types = ctranslate2.get_supported_compute_types(device)
    preferred = ['float16', 'int8_float16', 'float32'] if device == 'cuda' else ['int8', 'float32']
    compute = next((t for t in preferred if t in types), None)
    if compute is None:
        raise RuntimeError(f'Нет поддерживаемого типа вычислений на {device}.')
    model = WhisperModel(settings.model, device=device, compute_type=compute, num_workers=1)
    # Audio has already been decoded with FFmpeg. Do not decode/resample it twice.
    segments, info = model.transcribe(samples, language=settings.language, beam_size=settings.beam_size,
        word_timestamps=True, vad_filter=settings.vad_filter,
        condition_on_previous_text=settings.condition_on_previous_text, temperature=0.0,
        no_speech_threshold=settings.no_speech_threshold, log_prob_threshold=settings.log_prob_threshold,
        compression_ratio_threshold=settings.compression_ratio_threshold)
    result, raw_segments, diagnostics, unaligned = [], [], [], []
    # Materialize generator here: CUDA errors can happen during decoding.
    for s in segments:
        raw = asdict(s) if is_dataclass(s) else {
            'start': s.start, 'end': s.end, 'text': s.text,
            'words': [vars(w) for w in s.words or []]}
        raw_segments.append(json_evidence(raw))
        if not s.text.strip():
            continue
        a, b = finite_number(s.start), finite_number(s.end)
        if a is None or b is None or min(duration, b) <= max(0.0, a):
            entry = json_evidence({'start': s.start, 'end': s.end, 'text': s.text.strip(),
                                   'code': 'segment_time_invalid'})
            unaligned.append(entry)
            diagnostics.append(entry)
            continue
        start, end = max(0.0, a), min(duration, b)
        if (start, end) != (a, b):
            diagnostics.append({'code': 'segment_time_clipped', 'start': start, 'end': end})
        words = []
        reason = None
        for w in s.words or []:
            if not w.word.strip():
                continue
            a, b = finite_number(w.start), finite_number(w.end)
            if a is None or b is None or min(end, b) <= max(start, a):
                reason = 'word_time_invalid'
                break
            clipped = max(start, a), min(end, b)
            if clipped != (a, b):
                diagnostics.append({'code': 'word_time_clipped', 'start': clipped[0], 'end': clipped[1]})
            if words and invalid_word_order(words[-1], *clipped):
                reason = 'word_order_invalid'
                break
            probability = finite_number(w.probability)
            if probability is not None and not 0 <= probability <= 1:
                probability = None
            words.append(Word(*clipped, w.word, probability))
        # Preserve the full segment if some word timestamps are unusable.
        segment = TranscriptSegment(start, end, s.text.strip(), [] if reason else words)
        if reason is None and word_text_parts(segment) is None:
            reason = 'word_text_mismatch' if words else 'word_times_missing'
            segment.words = []
        if reason:
            diagnostics.append({'code': reason, 'start': start, 'end': end, 'text': segment.text})
        result.append(segment)
    return {'segments': [asdict(s) for s in result], 'language': info.language,
            'device': device, 'compute_type': compute, 'raw_segments': raw_segments,
            'diagnostics': diagnostics, 'unaligned_segments': unaligned}
