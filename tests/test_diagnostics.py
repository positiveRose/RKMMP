from src.diagnostics import uncovered_turns
from src.models import TranscriptSegment, Turn
import json
import pytest


def test_segment_fallback_covers_acoustic_hypothesis():
    turns = [Turn(0, 1, 'a'), Turn(.5, 2, 'b')]
    assert uncovered_turns(turns, [TranscriptSegment(0, 2, 'Да ага', [])], 2) == []


def test_segment_fallback_warning_is_deduplicated_per_interval():
    from src.diagnostics import MESSAGES, result_diagnostics

    items = [dict(code="word_time_invalid", start=0, end=1), dict(code="segment_fallback", start=0, end=1)]
    first = result_diagnostics({}, [], [], 4, items)
    assert first["warnings"] == [MESSAGES["word_time_invalid"]]
    assert first["alignment_diagnostics"] == items
    items.append(dict(code="segment_fallback", start=2, end=3))
    assert MESSAGES["segment_fallback"] in result_diagnostics({}, [], [], 4, items)["warnings"]


def test_uncovered_parts_are_candidates_with_original_ids():
    turns = [Turn(0, 3, 'a')]
    result = uncovered_turns(turns, [TranscriptSegment(1, 2, 'Да')], 3)
    assert result == [{'start': 0, 'end': 1, 'speaker': 'a'}, {'start': 2, 'end': 3, 'speaker': 'a'}]


def test_replay_handles_empty_words_and_resumed_timing(tmp_path):
    from diagnose_sample import write_word_rows, historical_timing
    path = tmp_path / 'empty.tsv'
    write_word_rows(path, [])
    assert path.read_text(encoding='utf-8-sig').startswith('asr_segment\tstart\tend')
    timing = historical_timing({'stages': {'diarization': {'seconds': 2}, 'transcription': {'seconds': 3}},
                                'total_pipeline_seconds': None}, 60)
    assert timing == {'diarization': 2, 'transcription': 3, 'total': None, 'other': None, 'real_time_factor': None}
    assert historical_timing({'stages': {'a': {'seconds': 2}}, 'total_pipeline_seconds': 6}, 3)['other'] == 4


@pytest.mark.parametrize('device,expected', [('not_used', False), ('cuda', None)])
def test_validation_does_not_invent_model_execution(tmp_path, monkeypatch, device, expected):
    import validate_recording
    from src.models import Dialogue
    from src.document_export import export_documents
    dialogue = Dialogue('test.wav', 'ru', 1, '2026-11-19', {}, [], metadata={
        'settings': {}, 'diarization_device': 'cpu', 'transcription_device': device})
    paths = export_documents(dialogue, tmp_path)
    monkeypatch.setattr(validate_recording, 'process_recording', lambda *a, **k: (dialogue, paths))
    report = validate_recording.validate(tmp_path / 'test.wav')
    assert report['models_ran'] is expected
    assert report['pipeline_completed'] is True
    assert json.loads((paths['json'].parent / 'validation.json').read_text(encoding='utf-8'))['models_ran'] is expected


def test_shared_diagnostics_keep_unplaced_text_and_skip_reason():
    from src.diagnostics import result_diagnostics
    transcription = {'unaligned_segments': [{'text': 'Ага'}], 'skipped': 'digital_silence'}
    details = result_diagnostics(transcription, [], [], 1, [{'code': 'segment_time_invalid'}])
    assert details['unaligned_asr'] == [{'text': 'Ага'}]
    assert details['transcription_skipped'] == 'digital_silence'
    assert 'Текст ASR сохранён' in details['warnings'][0]


def test_word_coverage_does_not_hide_unrecognized_acoustic_tail():
    from src.models import Word

    turns = [Turn(1, 2, "b")]
    segment = TranscriptSegment(0, 2, "Да", [Word(0, .5, "Да")])
    assert uncovered_turns(turns, [segment], 2) == [{"start": 1, "end": 2, "speaker": "b"}]
    segment.text = "Да хорошо"
    assert not uncovered_turns(turns, [segment], 2)
