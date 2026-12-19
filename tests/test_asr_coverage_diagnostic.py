import pytest

from diagnose_asr_coverage import canonical_info, covered, cut_pcm, independent_distance, select, shift_rows


def row(start, end):
    return {"start": start, "end": end, "text": "да", "words": [{"start": start, "end": end}]}


def test_pcm_slice_is_sample_exact():
    pcm = b"\x01\x02\x03\x04\x05\x06\x07\x08"
    assert cut_pcm(pcm, 1 / 16000, 3 / 16000) == b"\x03\x04\x05\x06"
    with pytest.raises(ValueError):
        cut_pcm(pcm, 1 / 32000, 3 / 16000)


def test_shift_changes_each_timestamp_once_and_keeps_raw():
    raw = [row(2.5, 4.1)]
    new = shift_rows(raw, 23, 14.5)
    assert new[0]["start"] == new[0]["words"][0]["start"] == 25.5
    assert new[0]["end"] == new[0]["words"][0]["end"] == 27.1
    assert raw == [row(2.5, 4.1)]
    with pytest.raises(ValueError):
        shift_rows(new, 23, 14.5)


def test_scope_includes_all_inside_even_unwanted_and_excludes_touching_edges():
    rows = [row(24, 25.5), row(25.5, 26), row(27, 28), row(30, 31.5), row(31.5, 32)]
    assert select(rows, (25.5, 31.5)) == [1, 2, 3]


@pytest.mark.parametrize("rows", [
    [row(25.4, 26)],
    [row(31, 31.6)],
    [{**row(25.5, 26), "words": [{"start": 25.4, "end": 26}]}],
    [row(24, 25)],
])
def test_scope_refuses_slicing_segments_or_unknown_absence(rows):
    with pytest.raises(ValueError):
        select(rows, (25.5, 31.5))


def test_coverage_counts_union_separately_per_speaker():
    turns = [{"start": a, "end": b, "speaker": s} for a, b, s in [(0, 3, "a"), (2, 4, "a"), (2, 5, "b")]]
    assert covered(1, 5, turns)["seconds"] == {"a": 3, "b": 3}


def test_independent_distance_recognizes_optimal_decompositions():
    assert independent_distance("ab", "ba") == [(0, 1, 1), (2, 0, 0)]
    assert independent_distance(["ага", "ага"], ["ага"]) == [(0, 1, 0)]


def test_decoder_default_serializations_are_equivalent_without_mutation():
    data = {"transcription_options": {"clip_timestamps": "0"}}
    assert canonical_info(data) == {"transcription_options": {"clip_timestamps": [0.0]}}
    assert data["transcription_options"]["clip_timestamps"] == "0"
