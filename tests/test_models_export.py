import json
import math
import pytest
from docx import Document
from config import Settings
from src.models import Dialogue, AlignedSegment, Turn, Word
from src.document_export import export_documents, timestamp


@pytest.fixture
def dialogue():
    return Dialogue('Диалог.mp4', 'ru', 6, '2026-11-11T00:00:00+00:00',
        {'SPEAKER_00': 'Говорящий 1', 'SPEAKER_01': 'Говорящий 2'},
        [AlignedSegment(.1, 1.9, 'SPEAKER_00', 'Обсудим проект?'),
         AlignedSegment(2.1, 3.8, 'SPEAKER_01', 'Да, обсудим.'),
         AlignedSegment(4.1, 5.8, 'SPEAKER_00', 'Хорошо.')])


@pytest.mark.parametrize('start,end', [(1, 1), (-1, 2), (2, 1), (math.nan, 2), (0, math.inf)])
def test_invalid_intervals(start, end):
    with pytest.raises(ValueError):
        Turn(start, end, 'a')


def test_roundtrip(dialogue):
    assert Dialogue.from_dict(json.loads(json.dumps(dialogue.to_dict()))).to_dict() == dialogue.to_dict()


def test_manual_export_sync_failure_does_not_publish(tmp_path, dialogue, monkeypatch):
    def fail(_):
        raise OSError("simulated flush error")

    monkeypatch.setattr("os.fsync", fail)
    with pytest.raises(OSError, match="simulated flush error"):
        export_documents(dialogue, tmp_path, max_bytes=1024**2, revision_id="a"*32)
    assert not list(tmp_path.iterdir())


def test_export_readable_complete_and_no_overwrite(tmp_path, dialogue):
    first = export_documents(dialogue, tmp_path)
    contents = {k: p.read_bytes() for k, p in first.items()}
    second = export_documents(dialogue, tmp_path)
    assert first['json'].parent != second['json'].parent
    assert all(p.read_bytes() == contents[k] for k, p in first.items())
    saved = json.loads(first['json'].read_text(encoding='utf-8'))
    assert saved['segments'][2]['speaker'] == saved['segments'][0]['speaker']
    text = first['txt'].read_text(encoding='utf-8')
    word = '\n'.join(p.text for p in Document(first['docx']).paragraphs)
    for fragment in ['Диалог.mp4', '00:00:00.100', 'Говорящий 2', 'Обсудим проект?', '2026-11-11']:
        assert fragment in text
        assert fragment in word


def test_unknown_speaker_and_empty_export(tmp_path, dialogue):
    dialogue.segments = [AlignedSegment(0, 1, None, 'Кто говорит?', uncertain=True)]
    paths = export_documents(dialogue, tmp_path)
    assert 'Говорящий не определён' in paths['txt'].read_text(encoding='utf-8')
    dialogue.segments = []
    assert 'Речь не распознана' in export_documents(dialogue, tmp_path)['txt'].read_text(encoding='utf-8')


def test_invalid_speaker_rejected(dialogue, tmp_path):
    dialogue.segments[0].speaker = 'wrong'
    with pytest.raises(ValueError):
        export_documents(dialogue, tmp_path)


def test_invalid_duration_rejected(dialogue):
    data = dialogue.to_dict()
    data['duration'] = 1
    with pytest.raises(ValueError):
        Dialogue.from_dict(data)


def test_timestamp_carry():
    assert timestamp(59.9999) == '00:01:00.000'
    assert timestamp(3661.2) == '01:01:01.200'


@pytest.mark.parametrize('kwargs', [{'device': 'wrong'}, {'num_speakers': 0}, {'num_speakers': 2.2}, {'beam_size': 0},
                                   {'diarization_model': 'pyannote/speaker-diarization-precision-2'}])
def test_settings_validation(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


@pytest.mark.parametrize('word', [
    {'start': .8, 'end': .2, 'text': 'Да'},
    {'start': -1, 'end': .2, 'text': 'Да'},
    {'start': 0, 'end': 2, 'text': 'Да'},
    {'start': 0, 'end': .2, 'text': 'Да', 'speaker': 'OTHER'},
    {'start': 0, 'end': .2, 'text': 'Да', 'overlapping_speakers': ['OTHER']},
])
def test_nested_words_are_revalidated_before_export(dialogue, tmp_path, word):
    dialogue.segments[0].start = 0
    dialogue.segments[0].end = 1
    dialogue.segments[0].words = [word]
    with pytest.raises(ValueError):
        export_documents(dialogue, tmp_path)


def test_unaligned_text_and_warnings_are_in_all_exports(dialogue, tmp_path):
    dialogue.segments = []
    dialogue.metadata.update(unaligned_asr=[{'text': 'Да, макет.', 'start': None, 'end': None}],
                             warnings=['Непригодные временные метки'])
    paths = export_documents(dialogue, tmp_path)
    text = paths['txt'].read_text(encoding='utf-8')
    docx = '\n'.join(p.text for p in Document(paths['docx']).paragraphs)
    assert 'Да, макет.' in text and 'Да, макет.' in docx
    assert 'Непригодные временные метки' in text and 'Непригодные временные метки' in docx
    assert 'Речь не распознана.' not in text
    assert Dialogue.from_dict(json.loads(paths['json'].read_text(encoding='utf-8'))).metadata == dialogue.metadata


def test_overlapping_word_roundtrip(dialogue):
    dialogue.segments[0].words = [{'start': .1, 'end': .9, 'text': 'Да', 'speaker': 'SPEAKER_00',
                                  'overlapping_speakers': ['SPEAKER_00', 'SPEAKER_01']}]
    assert Dialogue.from_dict(dialogue.to_dict()).to_dict() == dialogue.to_dict()


def test_control_character_in_title_does_not_break_docx(dialogue, tmp_path):
    dialogue.source = 'тест\x01.wav'
    assert export_documents(dialogue, tmp_path)['docx'].is_file()


@pytest.mark.parametrize('kwargs', [{'merge_gap': math.nan}, {'merge_gap': math.inf},
                                   {'beam_size': 1.2}, {'beam_size': True}])
def test_nonfinite_or_noninteger_settings_rejected(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)
