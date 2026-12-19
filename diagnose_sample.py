"""Replay saved real ML outputs without loading models. No new acoustic truth is inferred."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

from config import OUTPUTS
from accept_sample import save, sha, inspect_dialogue
from src.alignment import align, normalize_speakers, assign
from src.models import Dialogue, TranscriptSegment, Turn, Word


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def coverage(word, turns):
    spans = {}
    for turn in turns:
        a, b = max(word.start, turn.start), min(word.end, turn.end)
        if b > a:
            spans.setdefault(turn.speaker, []).append((a, b))
    scores = {}
    for speaker, intervals in spans.items():
        end, total = -1., 0.
        for a, b in sorted(intervals):
            total += max(0., b - max(a, end))
            end = max(end, b)
        scores[speaker] = total / (word.end - word.start)
    return scores


def compare_modes(reports):
    completed = [(p, load(p)) for p in reports if load(p).get('pipeline_completed')]
    forced = next((entry for entry in completed if entry[1]['settings']['num_speakers'] == 2), None)
    if not forced:
        raise ValueError('No successful forced-2 report')
    automatic = next((entry for entry in completed if entry[1]['settings']['num_speakers'] is None
        and entry[1]['preflight']['sha256'] == forced[1]['preflight']['sha256']), None)
    if not automatic:
        raise ValueError('No successful automatic-speaker report for the same audio; run external comparison first')
    base_asr = load(forced[0].parent / 'transcription_raw.json')
    words = [Word(**w) for s in base_asr['segments'] for w in s['words']]
    modes = {}
    for name, (path, report) in [('forced_2', forced), ('automatic', automatic)]:
        diar = load(path.parent / 'diarization_raw.json')
        regular, exclusive, speakers = normalize_speakers([Turn(**t) for t in diar['regular']],
                                                         [Turn(**t) for t in diar['exclusive']])
        modes[name] = {'report': str(path.resolve()), 'settings': report['settings'], 'speaker_count': len(speakers),
                       'regular': [asdict(t) for t in regular], 'exclusive': [asdict(t) for t in exclusive],
                       'word_assignments_using_same_forced_run_ASR': [assign(w, exclusive or regular,
                           report['settings']['min_speaker_coverage'])[0] for w in words],
                       'timing': report['stages'], 'metadata': report['metadata']}
    left, right = (modes[k]['word_assignments_using_same_forced_run_ASR'] for k in ['forced_2', 'automatic'])
    pairs = [(i, j) for i in range(len(words)) for j in range(i + 1, len(words))
             if None not in (left[i], left[j], right[i], right[j])]
    return {'modes': modes, 'word_pair_relationships_compared': len(pairs),
            'word_pair_same_cluster_relationship_changes': sum((left[i] == left[j]) != (right[i] == right[j]) for i, j in pairs),
            'interpretation': 'Comparison of model outputs, invariant to cluster label permutation; not accuracy. Human listening required.'}


def write_word_rows(path, rows):
    columns = ['asr_segment', 'start', 'end', 'duration', 'text', 'speaker', 'uncertain',
               'coverage', 'best_coverage', 'coverage_margin', 'asr_word_probability',
               'regular_assignment', 'raw_asr_segment_merged_into']
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def historical_timing(report, duration):
    timing = {k: v['seconds'] for k, v in report['stages'].items()}
    total = report.get('total_pipeline_seconds')
    timing.update(total=total, other=None if total is None else total - sum(timing.values()),
                  real_time_factor=None if total is None else total / duration)
    return timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--compare-modes', action='store_true', help='Compare latest successful forced/auto reports for identical audio')
    args = parser.parse_args()
    reports = sorted((OUTPUTS).glob('acceptance_*/report.json'), reverse=True)
    target = args.report or next(p for p in reports if load(p).get('pipeline_completed'))
    report = load(target)
    raw_diar = load(target.parent / 'diarization_raw.json')
    raw_asr = load(target.parent / 'transcription_raw.json')
    transcript_path = Path(report['checks']['exports']['json']['path'])
    dialogue = Dialogue.from_dict(load(transcript_path))
    export_paths = {k: Path(v['path']) for k, v in report['checks']['exports'].items()}
    export_check = inspect_dialogue(dialogue, export_paths, {'diarization': raw_diar, 'transcription': raw_asr})
    transcript = [TranscriptSegment(s['start'], s['end'], s['text'], [Word(**w) for w in s['words']])
                  for s in raw_asr['segments']]
    regular, exclusive, labels = normalize_speakers([Turn(**t) for t in raw_diar['regular']],
                                                   [Turn(**t) for t in raw_diar['exclusive']])
    settings = report['settings']
    replay = align(transcript, regular, exclusive, settings['merge_gap'], settings['min_speaker_coverage'])
    folder = OUTPUTS / ('diagnosis_' + datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex)
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, segment in enumerate(transcript):
        for word in segment.words:
            scores = coverage(word, exclusive or regular)
            ranked = sorted(scores.values(), reverse=True)
            speaker, uncertain = assign(word, exclusive or regular, settings['min_speaker_coverage'])
            rows.append({'asr_segment': i, 'start': word.start, 'end': word.end,
                         'duration': word.end - word.start, 'text': word.text,
                         'speaker': speaker, 'uncertain': uncertain, 'coverage': scores,
                         'best_coverage': ranked[0] if ranked else 0.,
                         'coverage_margin': ranked[0] - (ranked[1] if len(ranked) > 1 else 0.) if ranked else 0.,
                         'asr_word_probability': word.probability,
                         'regular_assignment': assign(word, regular, settings['min_speaker_coverage']),
                         'raw_asr_segment_merged_into': next((j for j, s in enumerate(replay)
                             if any(w['start'] == word.start and w['end'] == word.end and w['text'] == word.text for w in s.words)), None)})
    write_word_rows(folder / 'words.tsv', rows)
    alternatives = {}
    for gap in (0., .2, .8):
        result = align(transcript, regular, exclusive, gap, settings['min_speaker_coverage'])
        assignments = [(w['start'], w['end'], w['speaker'], w['uncertain']) for s in result for w in s.words]
        expected = [(w['start'], w['end'], w['speaker'], w['uncertain']) for s in replay for w in s.words]
        alternatives[str(gap)] = {'segments': [asdict(s) for s in result],
                                  'word_assignments_unchanged': assignments == expected}
    raw_words = [w for s in raw_asr.get('_acceptance_evidence', {}).get('raw_segments', []) for w in s['words'] or []]
    clean_words = [w for s in transcript for w in s.words]
    timing = historical_timing(report, dialogue.duration)
    data = {'time_utc': datetime.now(timezone.utc).isoformat(), 'input_report': str(target.resolve()),
            'input_report_sha256': sha(target), 'transcript_sha_matches_report': sha(transcript_path) == report['checks']['exports']['json']['sha256'],
            'export_hashes_match_report': {k: sha(p) == report['checks']['exports'][k]['sha256'] for k, p in export_paths.items()},
            'export_consistency': {k: export_check[k] for k in ['json_roundtrip', 'txt_matches_json', 'docx_matches_txt']},
            'source_sha_matches_report': sha(Path(report['source'])) == report['preflight']['sha256'],
            'mode': 'saved_artifact_replay_no_new_ML_no_listening',
            'regular_equals_exclusive': regular == exclusive, 'raw_diarization': raw_diar,
            'replay_matches_saved_segments': [asdict(s) for s in replay] == [asdict(s) for s in dialogue.segments],
            'word_count': len(rows), 'asr_segment_count': len(transcript), 'word_rows': rows,
            'no_raw_word_timestamps_changed': len(raw_words) == len(clean_words) and all(
                a['start'] == b.start and a['end'] == b.end for a, b in zip(raw_words, clean_words)),
            'word_times_chronological': all(a.end <= b.start for a, b in zip(clean_words, clean_words[1:])),
            'words_outside_audio': [r for r in rows if r['start'] < 0 or r['end'] > dialogue.duration],
            'very_short_words_below_40ms': [r for r in rows if r['duration'] < .04 - 1e-9],
            'ambiguous_coverage_below_60percent': [r for r in rows if r['best_coverage'] < .6],
            'diarization_ends_past_audio': [asdict(t) for t in regular if t.end > dialogue.duration],
            'merge_gap_counterfactuals': alternatives, 'historical_timing_seconds': timing,
            'historical_load_init_inference_split': 'not recorded; cannot reconstruct from stage totals',
            'human_review_required': True, 'quality_acceptance_passed': False}
    if args.compare_modes:
        data['forced_automatic_comparison'] = compare_modes(reports)
    # Context clips are unfiltered copies of the saved normalized recording for listening.
    audio = Path(report['preflight']['prepared_audio']['path'])
    if audio.is_file():
        import soundfile as sf
        samples, rate = sf.read(audio, dtype='int16', always_2d=True)
        data['listening_clips'] = []
        for name, start, end in [('greeting_question', 0., 5.5), ('answer_intro', 5.8, 11.2),
                                 ('false_or_real_change', 11., dialogue.duration)]:
            end = min(end, dialogue.duration)
            if end <= start:
                continue
            path = folder / (name + '.wav')
            sf.write(path, samples[round(start * rate):round(end * rate)], rate, subtype='PCM_16')
            data['listening_clips'].append({'path': str(path), 'source_start': start, 'source_end': end})
    save(folder / 'diagnosis.json', data)
    print(json.dumps({k: data[k] for k in ['replay_matches_saved_segments', 'word_count', 'asr_segment_count',
        'regular_equals_exclusive', 'no_raw_word_timestamps_changed', 'historical_timing_seconds',
        'ambiguous_coverage_below_60percent', 'very_short_words_below_40ms']}, ensure_ascii=False, indent=2))
    print('REPORT:', folder / 'diagnosis.json')
    if not data['transcript_sha_matches_report']:
        raise SystemExit('Saved transcript hash differs from the original report.')
    if not data['replay_matches_saved_segments']:
        print('Replay differs from the saved result; compare code versions and diagnostics. Original artifacts were not changed.')


if __name__ == '__main__':
    main()
