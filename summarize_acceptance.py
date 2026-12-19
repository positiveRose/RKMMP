"""Summarize two existing acceptance reports without running models.

Creates a Russian listening table, word-level audit and lossless 10-second
WAV excerpts. Model flags are review prompts, never reference accuracy.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import uuid
import wave

from config import OUTPUTS


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def stamp(value):
    return f'{int(value // 60):02d}:{value % 60:06.3f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('auto', type=Path)
    parser.add_argument('forced2', type=Path)
    args = parser.parse_args()
    reports = {'auto': read(args.auto), 'forced2': read(args.forced2)}
    if any(not r.get('pipeline_completed') for r in reports.values()):
        raise ValueError('Both technical pipelines must complete before summarizing.')
    if reports['auto']['settings']['num_speakers'] is not None or reports['forced2']['settings']['num_speakers'] != 2:
        raise ValueError('Expected auto report, then forced2 report.')
    source = Path(reports['auto']['source'])
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if any(r['source'] != str(source) or r['preflight']['sha256'] != digest for r in reports.values()):
        raise ValueError('Sources must match and remain unchanged.')
    folder = OUTPUTS / ('second_acceptance_' + datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex)
    folder.mkdir()
    summary = {'reports': {'auto': str(args.auto.resolve()), 'forced2': str(args.forced2.resolve())},
               'source_sha256': digest, 'source_unchanged': True,
               'listened': False, 'acceptance_passed': False,
               'reference_metrics': None, 'modes': {}}
    lines = ['# Вторая приёмка: таблица для прослушивания', '',
             'Это вывод моделей. Голоса и текст ещё не подтверждены прослушиванием.',
             'ID действуют внутри режима; номера между режимами не означают одну личность.',
             'WER/CER/DER не вычислялись. Флаги ниже — поводы проверки, не доказанные ошибки.', '']
    for mode, report in reports.items():
        dialogue = read(Path(report['checks']['exports']['json']['path']))
        raw = read(Path(summary['reports'][mode]).parent / 'transcription_raw.json')
        words = [w for s in dialogue['segments'] for w in s['words']]
        fallback = [s for s in dialogue['segments'] if not s['words']]
        flags = []
        for word in words:
            reasons = []
            if word.get('probability') is not None and word['probability'] < .5:
                reasons.append('ASR probability < 0.5 (не калиброванная точность)')
            if word['end'] - word['start'] < .06:
                reasons.append('длительность слова < 60 мс')
            if word.get('uncertain') or word.get('speaker') is None:
                reasons.append('неопределённое назначение')
            if word.get('overlapping_speakers'):
                reasons.append('модельное перекрытие')
            if reasons:
                flags.append(dict(word, reasons=reasons))
        turns = dialogue['diarization']
        sequence = []
        for turn in turns:
            if not sequence or sequence[-1] != turn['speaker']:
                sequence.append(turn['speaker'])
        summary['modes'][mode] = {
            'speaker_count': len(dialogue['speakers']), 'regular_turns': len(turns),
            'exclusive_turns': len(dialogue['exclusive_diarization']),
            'sequence': sequence, 'turns': turns, 'overlaps': dialogue['overlaps'],
            'segments': dialogue['segments'], 'word_count': len(words), 'word_review_flags': flags,
            'segments_without_word_timestamps': fallback,
            'unknown_words': sum(w.get('speaker') is None for w in words),
            'unknown_or_uncertain_segments': report['checks']['unknown_or_uncertain'],
            'model_ABA_only': report['checks']['model_ABA_pattern_only'],
            'total_pipeline_seconds': report['total_pipeline_seconds'],
            'stages': report['stages'], 'checks': report['checks'],
            'asr_text': ' '.join(s['text'].strip() for s in raw['segments']),
            'raw_asr_segments': raw.get('_acceptance_evidence', {}).get('raw_segments', [])}
        lines += [f'## {mode}', '',
                  f"Голосов: {len(dialogue['speakers'])}; интервалов: {len(turns)}; слов: {len(words)}.", '',
                  f'Реплик без словных отметок (согласование целиком): {len(fallback)}.', '',
                  '| Начало–конец | ID | Реплика модели | Проверить |',
                  '| --- | --- | --- | --- |']
        for s in dialogue['segments']:
            flags_text = ', '.join(filter(None, ['неопределено' if s['uncertain'] else '',
                                                 'перекрытие' if s['overlapping_speakers'] else '',
                                                 'нет словных отметок' if not s['words'] else '',
                                                 'короткая реплика' if s['end'] - s['start'] < 1 else '']))
            lines.append(f"| {stamp(s['start'])}–{stamp(s['end'])} | {s['speaker'] or '?'} | {s['text'].replace('|', '/')} | {flags_text} |")
        lines += ['', '### Слова для сверки', '']
        for w in flags:
            lines.append(f"- {stamp(w['start'])}–{stamp(w['end'])}: «{w['text'].strip()}» ({'; '.join(w['reasons'])}).")
        lines.append('')
    summary['asr_text_equal'] = summary['modes']['auto']['asr_text'] == summary['modes']['forced2']['asr_text']
    # Copy PCM frames only; the source is opened read-only. Excerpts cover the
    # whole minute so review does not silently exclude model-missed speech.
    clips = []
    with wave.open(str(source), 'rb') as recording:
        rate, frames, params = recording.getframerate(), recording.getnframes(), recording.getparams()
        for begin in range(0, frames, rate * 10):
            end = min(frames, begin + rate * 10)
            name = f'listen_{begin // rate:03d}_{end / rate:06.2f}.wav'
            recording.setpos(begin)
            pcm = recording.readframes(end - begin)
            with wave.open(str(folder / name), 'wb') as clip:
                clip.setparams(params)
                clip.writeframes(pcm)
            with wave.open(str(folder / name), 'rb') as clip:
                if clip.readframes(clip.getnframes()) != pcm:
                    raise ValueError('Excerpt PCM verification failed.')
            clips.append({'path': name, 'start': begin / rate, 'end': end / rate})
    summary['clips'] = clips
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError('Source changed during analysis.')
    lines += ['## Фрагменты исходника', '', 'Таймкоды таблицы относятся к исходной записи; внутри фрагмента отсчёт начинается с нуля.', '']
    for clip in clips:
        lines.append(f"- [{stamp(clip['start'])}–{stamp(clip['end'])}]({clip['path']})")
    (folder / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    (folder / 'review.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(folder)


if __name__ == '__main__':
    main()
