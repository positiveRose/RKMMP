import pytest
from src.alignment import align, normalize_speakers, overlapping_intervals, assign
from src.models import Turn, Word, TranscriptSegment


def test_returning_speaker_uses_original_id():
    turns, exclusive, labels = normalize_speakers(
        [Turn(0, 2, 'voice_z'), Turn(2, 4, 'voice_a'), Turn(4, 6, 'voice_z')], [])
    transcript = [TranscriptSegment(0, 6, 'Привет. Да! Проект.',
        [Word(.1, 1.8, ' Привет.'), Word(2.1, 3.8, ' Да!'), Word(4.1, 5.8, ' Проект.')])]
    result = align(transcript, turns, exclusive)
    assert [s.speaker for s in result] == ['SPEAKER_00', 'SPEAKER_01', 'SPEAKER_00']
    assert labels == {'SPEAKER_00': 'Говорящий 1', 'SPEAKER_01': 'Говорящий 2'}


def test_unknown_in_gap_and_tie():
    assert assign(Word(3, 4, 'текст'), [Turn(0, 1, 'a')], .5) == (None, True)
    assert assign(Word(0, 2, 'текст'), [Turn(0, 1, 'a'), Turn(1, 2, 'b')], .5) == (None, True)


def test_insufficient_coverage_is_unknown():
    assert assign(Word(0, 5, 'текст'), [Turn(0, 1, 'a')], .5) == (None, True)


def test_duplicate_tracks_do_not_inflate_coverage():
    assert assign(Word(0, 4, 'текст'), [Turn(0, 1, 'a'), Turn(0, 1, 'a')], .5) == (None, True)


def test_exclusive_alignment_preserves_regular_overlap():
    regular = [Turn(0, 3, 'a'), Turn(1, 2, 'b')]
    exclusive = [Turn(0, 1, 'a'), Turn(1, 2, 'b'), Turn(2, 3, 'a')]
    result = align([TranscriptSegment(1.1, 1.8, 'Да.')], regular, exclusive)
    assert result[0].speaker == 'b'
    assert result[0].overlapping_speakers == ['a', 'b']
    assert overlapping_intervals(regular) == [{'start': 1, 'end': 2, 'speakers': ['a', 'b']}]


def test_touching_intervals_are_not_overlapping():
    assert overlapping_intervals([Turn(0, 1, 'a'), Turn(1, 2, 'b')]) == []


def test_words_merge_and_keep_punctuation():
    seg = TranscriptSegment(0, 2, 'Привет, мир!',
        [Word(.1, .4, ' Привет'), Word(.4, .5, ','), Word(.6, 1.5, ' мир!')])
    result = align([seg], [Turn(0, 2, 'a')], [])
    assert len(result) == 1
    assert result[0].text == 'Привет, мир!'
    assert len(result[0].words) == 3


def test_long_pause_is_not_merged():
    segs = [TranscriptSegment(0, 1, 'Да.'), TranscriptSegment(10, 11, 'Снова.')]
    assert len(align(segs, [Turn(0, 11, 'a')], [])) == 2


def test_empty_transcript():
    assert align([], [], []) == []


@pytest.mark.parametrize('text,tokens', [
    ('Как-то, да!', [' Как', '-то', ',', ' да', '!']),
    ('Ростов-на-Дону', [' Ростов', '-на', '-Дону']),
    ('Да — ага.', [' Да', ' —', ' ага', '.']),
    ('«Кто?»', [' «', 'Кто', '?', '»']),
])
def test_preserve_original_token_spacing(text, tokens):
    words = [Word(i / 10, (i + 1) / 10, token) for i, token in enumerate(tokens)]
    result = align([TranscriptSegment(0, 1, text, words)], [Turn(0, 1, 'a')], [])
    assert ''.join(s.text for s in result) == text


def test_partial_words_keep_full_text_as_flagged_fallback():
    diagnostics = []
    segment = TranscriptSegment(0, 1, 'Да, ага.', [Word(.1, .3, ' Да,')])
    result = align([segment], [Turn(0, 1, 'a')], [], diagnostics=diagnostics)
    assert result[0].text == 'Да, ага.'
    assert result[0].words == []
    assert diagnostics[0]['code'] == 'word_text_mismatch'


@pytest.mark.parametrize('reverse', [False, True])
def test_word_and_segment_alignment_do_not_merge(reverse):
    first = TranscriptSegment(0, .4, 'Да', [] if reverse else [Word(0, .4, 'Да')])
    second = TranscriptSegment(.5, .8, 'Ага', [Word(.5, .8, 'Ага')] if reverse else [])
    result = align([first, second], [Turn(0, 1, 'a')], [])
    assert [s.text for s in result] == ['Да', 'Ага']
    assert [bool(s.words) for s in result] == [not reverse, reverse]


def test_no_merge_across_another_acoustic_speaker():
    turns = [Turn(0, .2, 'a'), Turn(.3, .5, 'b'), Turn(.6, .8, 'a')]
    seg = TranscriptSegment(0, .8, 'Да ага', [Word(0, .2, 'Да'), Word(.6, .8, 'ага')])
    result = align([seg], turns, [])
    assert [s.text for s in result] == ['Да', 'ага']
    assert [s.speaker for s in result] == ['a', 'a']


def test_segment_fallback_with_two_speakers_is_uncertain():
    turns = [Turn(0, 2, "a"), Turn(2, 3, "b")]
    result = align([TranscriptSegment(0, 3, "Хорошо.")], turns, turns)
    assert result[0].speaker == "a"
    assert result[0].uncertain
    assert assign(result[0], turns, .5, segment_tracks=turns) == ("a", True)
    assert assign(Word(0, 3, "Да"), turns, .5) == ("a", False)


def test_acoustic_bounds_are_clipped_before_speaker_normalization():
    from src.alignment import bounded_speakers

    diagnostics = []
    raw = {"regular": [dict(start=1, end=2.4, speaker="a"), dict(start=2, end=3, speaker="b")],
           "exclusive": [dict(start=1, end=2.4, speaker="a")]}
    regular, exclusive, speakers = bounded_speakers(raw, 2, diagnostics)
    assert regular == exclusive == [Turn(1, 2, "SPEAKER_00")]
    assert len(speakers) == 1
    assert raw["regular"][0]["end"] == 2.4
    assert [item["code"] for item in diagnostics] == [
        "turn_time_clipped", "turn_time_invalid", "turn_time_clipped"]
