import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.document_export import export_documents
from src.models import AlignedSegment, Dialogue


@pytest.fixture
def app(ui_access):
    workspace_root = ui_access.directory()
    segments = [
        AlignedSegment(0, 1, "S0", "обычная", []),
        AlignedSegment(1, 2, "S1", "сомнение", [{"start": 1.1, "end": 1.7, "text": "сомнение"}], uncertain=True),
        AlignedSegment(2, 3, None, "неизвестно", [], uncertain=True),
    ]
    dialogue = Dialogue("record.wav", "ru", 3, "test", {"S0": "Первый", "S1": "Второй"}, segments)
    paths = export_documents(dialogue, workspace_root / "results")
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    at.session_state["reference"] = paths["json"].parent.name
    at.session_state["revision"] = "initial"
    return at, paths


def current_paths(at, access):
    folder = access.directory() / "results" / at.session_state["reference"]
    return {ext: folder / f"transcript.{ext}" for ext in ("txt", "json", "docx")}


def current_dialogue(at, access):
    return json.loads(current_paths(at, access)["json"].read_text(encoding="utf-8"))


def apply_edit(at, edit, row=1):
    # AppTest exposes no data-editor setter; inject Streamlit's editor widget state.
    key = "editor_" + at.session_state["revision"]
    at.session_state[key] = {"edited_rows": {row: edit}, "added_rows": [], "deleted_rows": []}
    next(b for b in at.button if b.label.startswith("Сохранить")).click().run()
    assert not at.exception
    assert not at.error


def test_text_edit_does_not_confirm_uncertain_speaker(app, ui_access):
    at, _ = app
    at.run()
    apply_edit(at, {"text": "новый текст"})
    assert current_dialogue(at, ui_access)["segments"][1]["uncertain"] is True


@pytest.mark.parametrize(("edit", "row", "speaker", "uncertain", "text"), [
    ({"speaker": "S0"}, 1, "S0", False, "сомнение"),
    ({"speaker": "S0", "text": "новый"}, 1, "S0", False, "новый"),
    ({"speaker": None}, 1, None, True, "сомнение"),
    ({"text": "новый"}, 2, None, True, "новый"),
    ({"text": "новый"}, 0, "S0", False, "новый"),
])
def test_manual_edit_exports_revision(app, edit, row, speaker, uncertain, text, ui_access):
    at, old = app
    original = {k: p.read_bytes() for k, p in old.items()}
    at.run()
    apply_edit(at, edit, row)
    data = current_dialogue(at, ui_access)
    current = data["segments"][row]
    assert (current["speaker"], current["uncertain"], current["text"], current["words"]) == (speaker, uncertain, text, [])
    assert (current["start"], current["end"]) == (row, row + 1)
    new = current_paths(at, ui_access)
    assert set(new) == {"docx", "txt", "json"}
    assert all(new[k].is_file() and new[k] != old[k] and old[k].read_bytes() == original[k] for k in old)
    assert json.loads(new["json"].read_text(encoding="utf-8")) == data
    assert data["metadata"]["manual_edits"] is True
    assert at.session_state["revision"] != "initial"


def test_view_renders_readonly_status_without_changing_original(app, ui_access):
    at, paths = app
    original = current_dialogue(at, ui_access)
    before = {k: p.read_bytes() for k, p in paths.items()}
    at.run()
    assert not at.exception
    table = at.dataframe[0]
    assert table.value["speaker_status"].tolist() == ["Назначен", "Неуверенное назначение", "Не определён"]
    assert table.value["speaker"].dropna().tolist() == ["S0", "S1"]
    assert table.value["speaker"].isna().tolist() == [False, False, True]
    assert json.loads(table.proto.columns)["speaker_status"]["disabled"] is True
    assert current_dialogue(at, ui_access) == original
    assert {k: p.read_bytes() for k, p in paths.items()} == before
