import json
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from src.document_export import export_documents
from src.models import AlignedSegment, Dialogue


@pytest.fixture
def app(tmp_path):
    segments = [
        AlignedSegment(0, 1, "S0", "обычная", []),
        AlignedSegment(1, 2, "S1", "сомнение", [{"start": 1.1, "end": 1.7, "text": "сомнение"}], uncertain=True),
        AlignedSegment(2, 3, None, "неизвестно", [], uncertain=True),
    ]
    dialogue = Dialogue("record.wav", "ru", 3, "test", {"S0": "Первый", "S1": "Второй"}, segments)
    paths = export_documents(dialogue, tmp_path / "outputs")
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    at.session_state["dialogue"] = dialogue.to_dict()
    at.session_state["paths"] = {k: str(v) for k, v in paths.items()}
    at.session_state["revision"] = "initial"
    with patch("config.ROOT", tmp_path):
        yield at, paths


def apply_edit(at, edit, row=1):
    # AppTest exposes no data-editor setter; inject Streamlit's editor widget state.
    key = "editor_" + at.session_state["revision"]
    at.session_state[key] = {"edited_rows": {row: edit}, "added_rows": [], "deleted_rows": []}
    next(b for b in at.button if b.label.startswith("Сохранить")).click().run()
    assert not at.exception
    assert not at.error


def test_text_edit_does_not_confirm_uncertain_speaker(app):
    at, _ = app
    at.run()
    apply_edit(at, {"text": "новый текст"})
    assert at.session_state["dialogue"]["segments"][1]["uncertain"] is True


@pytest.mark.parametrize(("edit", "row", "speaker", "uncertain", "text"), [
    ({"speaker": "S0"}, 1, "S0", False, "сомнение"),
    ({"speaker": "S0", "text": "новый"}, 1, "S0", False, "новый"),
    ({"speaker": None}, 1, None, True, "сомнение"),
    ({"text": "новый"}, 2, None, True, "новый"),
    ({"text": "новый"}, 0, "S0", False, "новый"),
])
def test_manual_edit_exports_revision(app, edit, row, speaker, uncertain, text):
    at, old = app
    original = {k: p.read_bytes() for k, p in old.items()}
    at.run()
    apply_edit(at, edit, row)
    data = at.session_state["dialogue"]
    current = data["segments"][row]
    assert (current["speaker"], current["uncertain"], current["text"], current["words"]) == (speaker, uncertain, text, [])
    assert (current["start"], current["end"]) == (row, row + 1)
    new = {k: Path(p) for k, p in at.session_state["paths"].items()}
    assert set(new) == {"docx", "txt", "json"}
    assert all(new[k].is_file() and new[k] != old[k] and old[k].read_bytes() == original[k] for k in old)
    assert json.loads(new["json"].read_text(encoding="utf-8")) == data
    assert data["metadata"]["manual_edits"] is True
    assert at.session_state["revision"] != "initial"


def test_view_renders_readonly_status_without_changing_original(app):
    at, paths = app
    original = at.session_state["dialogue"]
    before = {k: p.read_bytes() for k, p in paths.items()}
    at.run()
    assert not at.exception
    table = at.dataframe[0]
    assert table.value["speaker_status"].tolist() == ["Назначен", "Неуверенное назначение", "Не определён"]
    assert table.value["speaker"].dropna().tolist() == ["S0", "S1"]
    assert table.value["speaker"].isna().tolist() == [False, False, True]
    assert json.loads(table.proto.columns)["speaker_status"]["disabled"] is True
    assert at.session_state["dialogue"] == original
    assert {k: p.read_bytes() for k, p in paths.items()} == before
