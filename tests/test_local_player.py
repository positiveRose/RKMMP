import pytest

from src.models import AlignedSegment
from src.ui_audio import player


@pytest.mark.parametrize("changes, expected", [
    ({}, 8.580),
    ({"job": "other"}, None),
    ({"ref": "other"}, None),
    ({"revision": 2}, None),
    ({"position": -1}, None),
    ({"position": "8.580"}, None),
    ({"position": True}, None),
    ({"position": float("inf")}, None),
])
def test_player_only_accepts_current_position(monkeypatch, changes, expected):
    def component(name, *, js, css):
        def render(*, key, data, on_position_change):
            assert key == "recording_sample"
            assert data["intervals"] == [[8.580, 9.91]]
            assert data["start"] == 8.580 and data["cleaned"]
            return {"position": {"job": "sample", "ref": "version", "revision": 3,
                                 "position": 8.580, **changes}}

        return render

    monkeypatch.setattr("src.ui_audio.st.components.v2.component", component)
    rows = [AlignedSegment(8.580, 9.91, None, "Тест")]
    assert player("sample", 8.580, 3, False, cleaned=True, segments=rows, ref="version") == expected
