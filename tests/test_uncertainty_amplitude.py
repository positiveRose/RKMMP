import math

import numpy as np
import pytest

from diagnose_asr_coverage import shift_rows
from diagnose_uncertainty_amplitude import change_assignment, coverage, dbfs, envelope, levels, rms, transformed


def turns(*values):
    return [{"start": a, "end": b, "speaker": s} for a, b, s in values]


def test_rms_and_dbfs_known_values():
    assert rms([0, 1, 0, -1]) == pytest.approx(1 / math.sqrt(2))
    assert dbfs(.5) == pytest.approx(-6.020599913)
    assert dbfs(0) is None


def test_zero_signal_has_no_finite_jump():
    result = levels(np.zeros(8), 4, 4)
    assert list(result[:, 2]) == [0, 0]
    assert np.isnan(result[:, 4:6]).all()


def test_known_jump_and_exact_frame_centers():
    result = levels(np.array([.25, .25, .5, .5]), 2, 2)
    assert result[:, 1].tolist() == [1 / 16000, 3 / 16000]
    assert result[1, 5] == pytest.approx(6.020599913)
    assert result[1, 6] == .25


def test_gain_quantization_and_overflow():
    pcm = np.array([-32768, -300, 300, 32767], dtype=np.int16)
    assert transformed(pcm, .5).tolist() == [-16384, -150, 150, 16384]
    with pytest.raises(ValueError, match="clip"):
        transformed(pcm, 2)
    assert pcm.tolist() == [-32768, -300, 300, 32767]


def test_both_envelopes_preserve_length_and_have_matching_center_and_outside():
    quick, slow = [envelope(96000, 3, ms) for ms in (5, 50)]
    assert quick.shape == slow.shape == (96000,)
    assert quick[48000] == slow[48000] == pytest.approx(.75)
    assert np.array_equal(quick[:47600], slow[:47600])
    assert np.array_equal(quick[48400:], slow[48400:])
    assert np.max(np.abs(np.diff(quick))) < .01 and np.min(quick) == .5


def test_original_time_mapping_preserves_text_and_source():
    row = {"start": 1.25, "end": 2, "text": "Ага", "words": [{"start": 1.5, "end": 2, "word": "Ага"}]}
    shifted, = shift_rows([row], 25, 6)
    assert shifted["words"][0] == {"start": 26.5, "end": 27, "word": "Ага"}
    assert row["start"] == 1.25 and row["words"][0]["start"] == 1.5


def test_union_of_same_cluster_and_actual_simultaneous_duration():
    data = coverage(0, 1, turns((0, .6, "a"), (.4, .9, "a"), (.1, 1, "b")))
    assert data["fractions"] == pytest.approx({"a": .9, "b": .9})
    assert data["simultaneous"] == pytest.approx(.8)
    assert change_assignment("a", False, data, "D1")[:2] == ("a", True)
    assert change_assignment("a", False, data, "D2")[:2] == (None, True)


def test_short_word_below_threshold_and_preserve_existing_unknown():
    data = coverage(0, .01, turns((0, .01, "a"), (0, .0089, "b")))
    assert change_assignment("a", False, data, "D1")[:2] == ("a", False)
    assert change_assignment(None, True, coverage(0, .01, []), "D2") == (None, True, "already_unknown")


@pytest.mark.parametrize("bounds", [(2, 1), (0, 0), (-1, 1), (0, float("nan"))])
def test_bad_word_interval_preserves_original_assignment(bounds):
    assert change_assignment("a", False, coverage(*bounds, []), "D2") == ("a", False, "invalid_interval")
