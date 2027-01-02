"""Diagnostics describe model output, never reconstruct missing speech or identities."""

from src.models import word_text_parts


MESSAGES = {
    'turn_time_clipped': 'Акустический интервал ограничен длительностью записи.',
    'turn_time_invalid': 'Акустический интервал за пределами записи исключён из сопоставления.',
    'segment_time_invalid': 'Текст ASR сохранён без привязки ко времени: границы сегмента непригодны.',
    'segment_time_clipped': 'Границы ASR-сегмента ограничены длительностью записи.',
    'word_time_clipped': 'Границы слова ограничены границами ASR-сегмента.',
    'word_time_invalid': 'Текст сохранён целиком; повреждены временные метки слов, назначение только по сегменту.',
    'word_order_invalid': 'Текст сохранён целиком; нарушен порядок времён слов, назначение только по сегменту.',
    'word_text_mismatch': 'Текст сохранён целиком; список слов неполон или отличается от текста ASR.',
    'word_times_missing': 'Словные метки отсутствуют; назначение говорящего только по сегменту.',
    'segment_fallback': 'Назначение по целому сегменту, без проверки времени каждого слова.',
}


def diagnostic_messages(items):
    return list(dict.fromkeys(MESSAGES.get(item['code'], item['code']) for item in items))


def uncovered_turns(turns, segments, duration):
    """Subtract ASR coverage (including segment fallback) from acoustic hypotheses."""
    coverage = []
    for segment in segments:
        if segment.text.strip():
            coverage.extend(segment.words if word_text_parts(segment) is not None else [segment])
    coverage.sort(key=lambda item: item.start)
    result = []
    for turn in turns:
        cursor, end = turn.start, min(duration, turn.end)
        for segment in coverage:
            if segment.end <= cursor or segment.start >= end:
                continue
            if segment.start > cursor:
                result.append({'start': cursor, 'end': segment.start, 'speaker': turn.speaker})
            cursor = max(cursor, segment.end)
        if cursor < end:
            result.append({'start': cursor, 'end': end, 'speaker': turn.speaker})
    return result


def result_diagnostics(transcription, segments, turns, duration, diagnostics):
    """The same diagnostic contract for normal runs and resumed acceptance runs."""
    uncovered = uncovered_turns(turns, segments, duration)
    explained = {(item.get("start"), item.get("end")) for item in diagnostics
                 if item["code"] in {"word_time_invalid", "word_order_invalid", "word_times_missing"}}
    warnings = diagnostic_messages(item for item in diagnostics if item["code"] != "segment_fallback"
                                   or (item.get("start"), item.get("end")) not in explained)
    if uncovered:
        warnings.append('Есть акустические интервалы без результата ASR; это кандидаты для прослушивания, не доказанные пропуски речи.')
    return {'warnings': warnings, 'alignment_diagnostics': diagnostics,
            'unaligned_asr': transcription.get('unaligned_segments', []),
            'possible_speech_without_asr': uncovered,
            'transcription_skipped': transcription.get('skipped')}
