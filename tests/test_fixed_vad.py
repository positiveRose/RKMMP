from dataclasses import asdict
import importlib

import numpy as np
import pytest

from diagnose_fixed_vad import FeatureAudit, check_restoration, project_window, sample_map


def test_sample_projection_and_actual_collector():
    module = importlib.import_module("faster_whisper.transcribe")
    chunks = [{"start": 2, "end": 5}, {"start": 8, "end": 10}]
    spans = sample_map(chunks, 12)
    assert spans == [(2, 5, 0, 3), (8, 10, 3, 5)]
    assert project_window(spans, 1, 4) == [[3, 5], [8, 9]]
    assert project_window(spans, 3, 5) == [[8, 10]]
    actual, _ = module.collect_chunks(np.arange(12, dtype=np.float32), chunks)
    audit = FeatureAudit(lambda audio: audio, np.array([2, 3, 4, 8, 9], dtype=np.float32))
    np.testing.assert_array_equal(audit(np.concatenate(actual)), [2, 3, 4, 8, 9])
    with pytest.raises(ValueError, match="projected PCM"):
        audit(np.arange(5, dtype=np.float32))


@pytest.mark.parametrize("chunks", [[], [{"start": 0.0, "end": 2}],
    [{"start": 0, "end": 3}, {"start": 2, "end": 4}], [{"start": 0, "end": 8}]])
def test_invalid_map(chunks):
    with pytest.raises(ValueError):
        sample_map(chunks, 5)


def test_restoration_at_join_and_word_midpoint():
    module = importlib.import_module("faster_whisper.transcribe")
    chunks = [{"start": 16000, "end": 32000}, {"start": 48000, "end": 64000}]
    spans = sample_map(chunks, 64000)
    segments = [module.Segment(1, 0, 0.5, 1, "x", [], 0, 1, 0, None, 0),
                module.Segment(2, 0, 0.9, 1.1, "y", [], 0, 1, 0,
                               [module.Word(0.9, 1.1, "y", 1)], 0)]
    initial = [asdict(x) for x in segments]
    actual = [asdict(x) for x in module.restore_speech_timestamps(iter(segments), chunks, 16000)]
    assert [(x["start"], x["end"]) for x in actual] == [(1.5, 2), (2.9, 3.1)]
    check_restoration(initial, actual, spans)
    with pytest.raises(ValueError, match="timestamp"):
        check_restoration(initial, initial, spans)
