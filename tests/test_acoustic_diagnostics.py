"""Numerical diagnostics only; these tests do not validate speaker identity."""
import json

import numpy as np

from investigate_acoustics import active_runs, cosine_matrix, finite_json


def test_cosine_ignores_invalid_vectors_without_contaminating_valid_pairs():
    result = cosine_matrix([[1., 0.], [0., 2.], [-3., 0.], [0., 0.], [np.nan, 1.]])
    np.testing.assert_allclose(result[:3, :3], [[1, 0, -1], [0, 1, 0], [-1, 0, 1]])
    assert np.isnan(result[3:]).all()
    assert np.isnan(result[:, 3:]).all()
    assert json.loads(json.dumps(finite_json(result), allow_nan=False))[3] == [None] * 5


def test_active_runs_clip_padding_and_discard_runs_outside_recording():
    class Frame:
        def __init__(self, middle):
            self.middle = middle

    class Window:
        step = .1

        def __getitem__(self, index):
            return Frame(.05 + index * self.step)

    result = active_runs(np.array([1, 1, 0, 1, 1, 0, 1], dtype=bool),
                         Window(), offset=-.1, limit=.35)
    np.testing.assert_allclose(result, [[0, .1], [.2, .35]])
