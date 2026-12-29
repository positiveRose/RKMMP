import sqlite3

import pytest

from src.document_export import docx_paragraphs, export_documents, plain_text
from src.local_editor import Draft, change, current_segments, materialize, merge, split, version_labels
from src.local_profile import create_profile
from src.local_store import LocalStore
from src.models import AlignedSegment, Dialogue
from src.rag.documents import docx_text, load_document


@pytest.fixture
def dialogue():
    return Dialogue("Диалог.wav", "ru", 8, "2026-12-29T12:00:00+03:00",
                    {"A": "Анна", "B": "Борис"},
                    [AlignedSegment(.25, 4, "A", "Раз два три четыре", uncertain=True),
                     AlignedSegment(4.5, 6, "B", "Пять шесть"),
                     AlignedSegment(7, 8, None, "Конец", uncertain=True)])


@pytest.fixture
def workspace(tmp_path, monkeypatch, dialogue):
    from src.storage_space import DEFAULT_RESERVE, Requirement
    monkeypatch.setattr("src.audio_jobs.temporary_storage", lambda: Requirement(tmp_path, DEFAULT_RESERVE))
    store = LocalStore(*create_profile(tmp_path))
    ref = export_documents(dialogue, store.access.directory() / "results")["json"].parent.name
    return store, ref


def test_split_merge_origins_and_manual_labels(dialogue):
    draft = {"0": {"text": "Раз два три четыре!"}, "names": {"B": "Иван"}, "checked": [0, 2]}
    draft = split(dialogue, draft, 0, 2, 1.275, "A", "B")
    edited = materialize(dialogue, draft)
    assert edited.speakers == {"A": "Анна", "B": "Иван"}
    assert [(s.start, s.end, s.speaker, s.text) for s in edited.segments[:2]] == [
        (.25, 1.275, "A", "Раз два"), (1.275, 4, "B", "три четыре!")]
    assert edited.metadata["local_origins"] == [[0], [0], [1], [2]]
    assert edited.metadata["local_checked"] == [3]
    assert dialogue.segments[0].text == "Раз два три четыре"
    merged = materialize(edited, merge(edited, {}, 1, "A"))
    assert merged.segments[1] == AlignedSegment(1.275, 6, "A", "три четыре! Пять шесть")
    assert merged.metadata["local_origins"] == [[0], [0, 1], [2]]
    assert merged.metadata["local_checked"] == [2]
    assert merged.segments[-1].speaker is None


@pytest.mark.parametrize("word,seconds", [(0, 2), (4, 2), (1, .25), (2, 4), (1, float("nan"))])
def test_bad_split_is_rejected(dialogue, word, seconds):
    with pytest.raises(ValueError):
        split(dialogue, {}, 0, word, seconds, "A", "B")


def test_legacy_draft_and_invalidated_words(dialogue):
    dialogue.segments[0].words = [{"start": .25, "end": 1, "text": "Раз", "speaker": "A"}]
    draft = {"0": {"speaker": "B", "text": "Текст изменён"}, "names": {"B": "Борис Иванов"}}
    edited = materialize(dialogue, draft)
    assert edited.segments[0] == AlignedSegment(.25, 4, "B", "Текст изменён")
    assert edited.speakers["B"] == "Борис Иванов"
    assert dialogue.segments[0].words
    with pytest.raises(ValueError):
        materialize(dialogue, change(dialogue, draft, 1, text="   "))
    with pytest.raises(ValueError):
        merge(dialogue, draft, 2, "A")


def test_draft_persists_conflict_retry_and_undo_redo(dialogue, workspace, monkeypatch):
    store, ref = workspace
    first = Draft(*store.draft(ref))
    stale = Draft(*store.draft(ref))
    changes = split(dialogue, {}, 0, 2, 1.275, "A", "B")
    with monkeypatch.context() as patch:
        def locked(*args):
            raise sqlite3.OperationalError("locked")
        patch.setattr(store, "save_draft", locked)
        first.record(store, ref, changes)
    assert first.failed and first.changes == changes
    first.flush(store, ref)
    assert not first.failed and store.draft(ref) == (1, changes)
    stale.record(store, ref, {"0": {"text": "Устаревший текст"}})
    assert stale.failed and store.draft(ref) == (1, changes)
    first.move(store, ref)
    assert store.draft(ref) == (2, {})
    first.move(store, ref, redo=True)
    reopened = LocalStore(store.root, store.subject)
    assert reopened.draft(ref) == (3, changes)
    assert current_segments(reopened, ref, dialogue) == materialize(dialogue, changes).segments


def test_structural_edit_roundtrip_with_three_exports(dialogue, workspace):
    store, ref = workspace
    draft = split(dialogue, {}, 0, 2, 1.275, "A", "B")
    draft = change(dialogue, draft, 1, speaker="A", text="Исправленный текст")
    draft = merge(dialogue, draft, 1, "B")
    rev = store.save_draft(ref, 0, draft)
    updated = materialize(dialogue, draft)
    saved = store.publish(ref, updated, rev)
    assert store.audio.result(ref).to_dict() == dialogue.to_dict()
    assert store.audio.result(saved).to_dict() == updated.to_dict()
    assert store.audio.read(saved, "txt").decode().splitlines() == plain_text(updated).splitlines()
    assert docx_text(store.audio.read(saved, "docx")) == docx_paragraphs(plain_text(updated))
    doc = load_document("transcript.json", store.audio.read(saved, "json"))
    assert [(b.start_seconds, b.end_seconds, b.speaker) for b in doc.blocks] == [
        (.25, 1.275, "A"), (1.275, 6, "B"), (7, 8, "UNKNOWN")]
    assert "Исправленный текст Пять шесть" in doc.text
    assert "Версия 1" in version_labels(store, [ref])[ref]


def test_editor_widgets_preserve_edits_across_navigation(workspace):
    from streamlit.testing.v1 import AppTest
    store, ref = workspace
    app = AppTest.from_string("""
from types import SimpleNamespace
import streamlit as st
from src.local_editor import edit

store = st.session_state.store
ref = st.session_state.ref
ui = SimpleNamespace(state=st.session_state, store=store, audio=store.audio)
edit(ui, ref, store.audio.result(ref), True, position=1.275)
""", default_timeout=10)
    app.session_state.store = store
    app.session_state.ref = ref

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception

    app.run()
    assert not app.exception
    app.button(key="edit_0").click().run()
    app.text_area[0].set_value("Новая фраза три четыре").run()
    assert store.draft(ref)[1]["0"]["text"] == "Новая фраза три четыре"
    click("Взять время с плеера")
    click("Подтвердить разделение")
    assert len(current_segments(store, ref, store.audio.result(ref))) == 4
    click("Отменить")
    assert len(current_segments(store, ref, store.audio.result(ref))) == 3
    click("Повторить")
    assert len(current_segments(store, ref, store.audio.result(ref))) == 4
    app.button(key="edit_0").click().run()
    click("Подтвердить объединение")
    assert len(current_segments(store, ref, store.audio.result(ref))) == 3
    click("Подтвердить сброс")
    assert store.draft(ref)[1] == {}


def test_versions_appear_immediately_and_are_grouped_by_job(dialogue, workspace):
    from config import Settings

    store, _ = workspace
    queue = store.audio.queue
    jobs = []
    for payload in [b"example-one", b"example-two"]:
        key = queue.submit(store.access.identity, dialogue.source, payload, Settings(device="cpu"))
        job = queue.claim("editor-test")
        output = queue.attempt_root(job) / "output"
        folder = export_documents(dialogue, output)["json"].parent.name
        queue.checkpoint(job, "export", "test")
        queue.complete(job, job.generation, folder)
        jobs.append(key)
    first, second = jobs
    assert "Версия 1" in version_labels(store, [first])[first]
    changes = split(dialogue, {}, 0, 2, 1.275, "A", "B")
    rev = store.save_draft(first, 0, changes)
    modified = store.publish(first, materialize(dialogue, changes), rev)
    assert "Версия 2" in version_labels(store, [modified])[modified]
    labels = version_labels(store, [first, second, modified])
    assert "Версия 1" in labels[first] and "Версия 1" in labels[second]
    assert "Версия 2" in labels[modified]
    assert labels[first] != labels[second]
    reopened = LocalStore(store.root, store.subject)
    assert version_labels(reopened, [modified]) == {modified: labels[modified]}
    assert store.job(modified, store.audio.result(modified)).id == first
    assert store.audio.result(second).to_dict() == dialogue.to_dict()
    assert store.audio.result(first).to_dict() == dialogue.to_dict()
    assert store.audio.result(modified).metadata["local_origins"] == [[0], [0], [1], [2]]


def test_uncertainty_and_overlaps_follow_the_selected_interval(dialogue):
    dialogue.overlaps = [{"start": 2.5, "end": 3.5, "speakers": ["A", "B"]}]
    draft = split(dialogue, {}, 0, 2, 1.275, "A", "B")
    first, second = materialize(dialogue, draft).segments[:2]
    assert first.uncertain and not second.uncertain
    assert not first.overlapping_speakers and second.overlapping_speakers == ["A", "B"]
    with pytest.raises(ValueError):
        merge(dialogue, draft, 0, None)
    assert materialize(dialogue, merge(dialogue, draft, 0, "A")).segments[0].uncertain


def test_speaker_filter_after_edit_and_reindex(workspace, dialogue):
    from config import Settings
    from src.rag.search import SearchFilter

    store, _ = workspace
    queue = store.audio.queue
    key = queue.submit(store.access.identity, dialogue.source, b"synthetic", Settings(device="cpu"))
    job = queue.claim("editor-test")
    folder = export_documents(dialogue, queue.attempt_root(job) / "output")["json"].parent.name
    queue.checkpoint(job, "export", "test")
    queue.complete(job, job.generation, folder)
    doc, _ = store.index(key)

    def hits(speaker):
        return store.rag.search("четыре", "BM25", 5, SearchFilter(doc.id, speaker=speaker), scoped=True)[1]

    assert hits("A") and not hits("B")
    changes = split(dialogue, {}, 0, 2, 1.275, "A", "B")
    updated = materialize(dialogue, changes)
    revision = store.save_draft(key, 0, changes)
    saved = store.publish(key, updated, revision)
    current, status = store.index(saved)
    assert status == "updated" and current.id == doc.id and current.version != doc.version
    assert len(store.rag.documents()) == 1 and store.source(current) == saved
    assert not hits("A")
    block = hits("B")[0].chunk.blocks[0]
    assert block.start_seconds == 1.275 and block.speaker == "B"
    assert store.index(saved)[1] == "duplicate"
