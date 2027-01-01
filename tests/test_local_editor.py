import sqlite3

import pytest

from src.document_export import docx_paragraphs, export_documents, plain_text
from src.audio_checkpoint import Execution
from threading import Event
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
    assert app.button(key="edit_0").label == "Изменить"
    assert app.button(key="check_0").label == "Проверить"
    app.button(key="check_0").click().run()
    assert app.button(key="check_0").label == "Снять"
    app.button(key="check_0").click().run()
    assert app.button(key="check_0").label == "Проверить"
    app.button(key="edit_0").click().run()
    assert app.button(key="edit_1").disabled
    app.text_area[0].set_value("Новая фраза три четыре").run()
    assert store.draft(ref)[1]["0"]["text"] == "Новая фраза три четыре"
    assert next(b for b in app.button if b.label == "Сохранить новую версию").disabled
    click("Готово")
    assert not next(b for b in app.button if b.label == "Сохранить новую версию").disabled
    app.button(key="edit_0").click().run()
    click("Взять время с плеера")
    click("Подтвердить разделение")
    assert len(current_segments(store, ref, store.audio.result(ref))) == 4
    app.button(key="edit_1").click().run()
    click("Отменить")
    assert not app.text_area
    assert not next(b for b in app.button if b.label == "Сохранить новую версию").disabled
    assert len(current_segments(store, ref, store.audio.result(ref))) == 3
    app.button(key="edit_1").click().run()
    click("Повторить")
    assert not app.text_area
    assert len(current_segments(store, ref, store.audio.result(ref))) == 4
    app.button(key="edit_0").click().run()
    click("Подтвердить объединение")
    assert len(current_segments(store, ref, store.audio.result(ref))) == 3
    click("Подтвердить сброс")
    assert store.draft(ref)[1] == {}


def test_filter_same_size_resets_page_and_prevents_nonadjacent_merge(dialogue, workspace, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("src.local_editor.PAGE_SIZE", 2)
    store, ref = workspace
    dialogue.duration = 12
    dialogue.segments = [AlignedSegment(i, i + 1, "A" if i % 2 == 0 else "B", f"Реплика {i}")
                         for i in range(12)]
    app = AppTest.from_string("""
from types import SimpleNamespace
import streamlit as st
from src.local_editor import edit
store, ref = st.session_state.store, st.session_state.ref
edit(SimpleNamespace(state=st.session_state, store=store, audio=store.audio),
     ref, st.session_state.dialogue, True)
""")
    app.session_state.store = store
    app.session_state.ref = ref
    app.session_state.dialogue = dialogue
    app.run()
    speaker = "draft_" + ref + "_filter"
    app.selectbox(key=speaker).select("A").run()
    app.number_input[0].set_value(2).run()
    assert app.button(key="edit_4")
    app.selectbox(key=speaker).select("B").run()
    assert not app.exception
    assert app.number_input[0].value == 1
    app.button(key="edit_1").click().run()
    assert not any(b.label == "Подтвердить объединение" for b in app.button)
    assert store.draft(ref) == (0, {})


def test_versions_appear_immediately_and_are_grouped_by_job(dialogue, workspace):
    from config import Settings

    store, _ = workspace
    queue = store.audio.queue
    jobs = []
    for payload in [b"example-one", b"example-two"]:
        key = queue.submit(store.access.identity, dialogue.source, payload, Settings(device="cpu"))
        job = queue.claim("editor-test")
        execution = Execution(queue, job, Event())
        execution.export(lambda: export_documents(dialogue, execution.output))
        queue.complete(job, *execution.export_reference)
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
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
from types import SimpleNamespace
import streamlit as st
from src.local_editor import edit
store, ref = st.session_state.store, st.session_state.ref
edit(SimpleNamespace(state=st.session_state, store=store, audio=store.audio),
     ref, store.audio.result(ref), True)
""")
    app.session_state.store = store
    app.session_state.ref = first
    app.run()
    app.button(key="edit_0").click().run()
    assert not app.exception
    assert next(b for b in app.button if b.label == "Подтвердить восстановление").disabled
    assert next(b for b in app.button if b.label == "Открыть эту версию").disabled
    assert store.draft(first) == (rev + 1, {})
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


@pytest.mark.parametrize("imported", [False, True])
def test_first_index_cannot_publish_two_versions_of_one_recording(workspace, dialogue, monkeypatch, imported):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from config import Settings
    from src.rag.store import IndexChanged

    store, _ = workspace
    queue = store.audio.queue
    key = queue.submit(store.access.identity, dialogue.source, b"synthetic", Settings(device="cpu"))
    job = queue.claim("editor-test")
    execution = Execution(queue, job, Event())
    execution.export(lambda: export_documents(dialogue, execution.output))
    queue.complete(job, *execution.export_reference)
    changes = split(dialogue, {}, 0, 2, 1.275, "A", "B")
    saved = store.publish(key, materialize(dialogue, changes), store.save_draft(key, 0, changes))

    if imported:
        store.rag.put("transcript.json", store.audio.read(key, "json"))
    snapshot = store.rag.snapshot()
    barrier = Barrier(2, timeout=10)
    first_done = Event()
    put = store.rag.put

    def synchronized_put(*args, **kwargs):
        barrier.wait()
        if kwargs["recording"][1] == saved:
            assert first_done.wait(10)
            return put(*args, **kwargs)
        try:
            return put(*args, **kwargs)
        finally:
            first_done.set()

    def index(reference):
        try:
            return store.index(reference, expected_snapshot=snapshot)
        except IndexChanged:
            return None

    with monkeypatch.context() as patch:
        patch.setattr(store.rag, "put", synchronized_put)
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(index, [key, saved]))

    assert outcomes[0] is not None and outcomes[1] is None
    current, = store.rag.documents()
    assert store.source(current) == key
    assert current.metadata["recording"] == job.id


def test_editor_rejects_new_recording_link_with_same_content(workspace, dialogue):
    from config import Settings
    from src.rag.store import IndexChanged

    store, _ = workspace
    queue = store.audio.queue
    key = queue.submit(store.access.identity, dialogue.source, b"synthetic", Settings(device="cpu"))
    job = queue.claim("editor-test")
    execution = Execution(queue, job, Event())
    execution.export(lambda: export_documents(dialogue, execution.output))
    queue.complete(job, *execution.export_reference)
    changes = split(dialogue, {}, 0, 2, 1.275, "A", "B")
    saved = store.publish(key, materialize(dialogue, changes), store.save_draft(key, 0, changes))
    store.rag.put("transcript.json", store.audio.read(key, "json"))
    docs, revision = store.rag.document_view()
    snapshot = store.rag.store.snapshot(docs)
    store.index(key)
    assert store.rag.snapshot() == snapshot
    with pytest.raises(IndexChanged):
        store.index(saved, expected_snapshot=snapshot, expected_archive=revision)
    current, = store.rag.documents()
    assert store.source(current) == key


def test_speaker_filter_after_edit_and_reindex(workspace, dialogue, monkeypatch):
    from config import Settings
    from src.rag.search import SearchFilter

    store, _ = workspace
    queue = store.audio.queue
    key = queue.submit(store.access.identity, dialogue.source, b"synthetic", Settings(device="cpu"))
    job = queue.claim("editor-test")
    execution = Execution(queue, job, Event())
    execution.export(lambda: export_documents(dialogue, execution.output))
    queue.complete(job, *execution.export_reference)
    doc, _ = store.index(key)

    def hits(speaker):
        return store.rag.search("четыре", "BM25", 5, SearchFilter(doc.id, speaker=speaker), scoped=True)[1]

    assert hits("A") and not hits("B")

    changes = split(dialogue, {}, 0, 2, 1.275, "A", "B")
    updated = materialize(dialogue, changes)
    revision = store.save_draft(key, 0, changes)
    saved = store.publish(key, updated, revision)
    from streamlit.testing.v1 import AppTest

    old_tab = AppTest.from_string("""
from types import SimpleNamespace
import streamlit as st
from src.local_editor import edit

store = st.session_state.store
ref = st.session_state.ref
ui = SimpleNamespace(state=st.session_state, store=store, audio=store.audio)
edit(ui, ref, store.audio.result(ref), True)
""", default_timeout=10)
    old_tab.session_state.store = store
    old_tab.session_state.ref = key
    old_tab.run()
    assert not old_tab.exception
    current, status = store.index(saved)
    assert status == "updated" and current.id == doc.id and current.version != doc.version
    assert len(store.rag.documents()) == 1 and store.source(current) == saved
    assert not hits("A")
    block = hits("B")[0].chunk.blocks[0]
    assert block.start_seconds == 1.275 and block.speaker == "B"
    assert store.index(saved)[1] == "duplicate"

    old_tab.run()
    assert not old_tab.exception
    next(b for b in old_tab.button if b.label == "Добавить в базу знаний").click().run()
    assert not old_tab.exception
    assert store.rag.documents() == (current,)
    assert any("измен" in msg.value.lower() for msg in old_tab.warning)
    assert hits("B") and not hits("A")

    assert next(b for b in old_tab.button if b.label == "Добавить в базу знаний").disabled
    old_tab.run()
    assert not old_tab.exception
    assert store.rag.documents() == (current,)
    assert hits("B") and not hits("A")
    next(b for b in old_tab.button if b.label == "Подтвердить проверку источника").click().run()
    assert store.rag.documents() == (current,)
    next(b for b in old_tab.button if b.label == "Добавить в базу знаний").click().run()
    assert not old_tab.exception
    assert store.source(store.rag.documents()[0]) == key
    assert hits("A") and not hits("B")
    original_index = store.index

    def change_after_write(ref, **kwargs):
        result = original_index(ref, **kwargs)
        original_index(saved)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(store, "index", change_after_write)
        next(b for b in old_tab.button if b.label == "Добавить в базу знаний").click().run()
    assert store.rag.documents() == (current,)
    next(b for b in old_tab.button if b.label == "Добавить в базу знаний").click().run()
    assert store.rag.documents() == (current,)
    assert not old_tab.exception
    assert any("измен" in msg.value.lower() for msg in old_tab.warning)


def test_export_preserves_short_utterances_and_overlap_without_inferred_speaker(tmp_path):
    import json
    from docx import Document

    dialogue = Dialogue("Тест.wav", "ru", 2, "2026-01-01T00:00:00Z", {"A": "Анна", "B": "Борис"},
                        [AlignedSegment(0, .125, "A", "Да"), AlignedSegment(.1, .5, None, "Ага",
                         uncertain=True, overlapping_speakers=["A", "B"]), AlignedSegment(1.9, 2, "B", "О!")],
                        overlaps=[{"start": .1, "end": .125, "speakers": ["A", "B"]}])
    paths = export_documents(dialogue, tmp_path)
    expected = ["[00:00:00.000 – 00:00:00.125] Анна (A):", "Да", "",
                "[00:00:00.100 – 00:00:00.500] Говорящий не определён (UNKNOWN) "
                "[неуверенное назначение] [перекрытие речи]:", "Ага", "",
                "[00:00:01.900 – 00:00:02.000] Борис (B):", "О!"]
    assert paths["txt"].read_text("utf8").splitlines()[-len(expected):] == expected
    assert [p.text for p in Document(paths["docx"]).paragraphs][-len(expected):] == expected
    raw = paths["json"].read_bytes()
    parsed = json.loads(raw)
    assert parsed["overlaps"] == [{"start": .1, "end": .125, "speakers": ["A", "B"]}]
    assert [(s["text"], s["speaker"]) for s in parsed["segments"]] == [("Да", "A"), ("Ага", None), ("О!", "B")]
    imported = load_document("transcript.json", raw)
    assert [block.speaker for block in imported.blocks] == ["A", "UNKNOWN", "B"]

def test_split_and_merge_preserve_line_breaks(dialogue):
    from src.local_editor import split, merge, materialize

    dialogue.segments[0].text = "Да,\n  согласен"
    segment = dialogue.segments[0]
    draft = split(dialogue, {}, 0, 1, (segment.start + segment.end) / 2, segment.speaker, segment.speaker)
    result = materialize(dialogue, merge(dialogue, draft, 0, segment.speaker))
    assert result.segments[0].text == "Да,\n  согласен"

def test_version_comparison_shows_review_and_speaker_changes(dialogue):
    from src.local_editor import _summary, materialize

    reviewed = materialize(dialogue, {"checked": [0]})
    assert "Проверено" in _summary(reviewed, 0)
    assert _summary(reviewed, 0) != _summary(dialogue, 0)
    changed = materialize(dialogue, {"0": {"speaker": "B"}})
    changed.speakers["B"] = dialogue.speakers["A"]
    assert _summary(dialogue, 0) != _summary(changed, 0)


def test_late_editor_events_do_not_revert_merged_text(workspace, dialogue, monkeypatch):
    from types import SimpleNamespace
    from src import local_editor

    store, ref = workspace
    draft = Draft(*store.draft(ref))
    ui = SimpleNamespace(state={"draft_" + ref + "_editing": 0}, store=store)
    callbacks = []

    def capture(*args, **kwargs):
        ui.state[kwargs["key"]] = "A" if kwargs["args"][0] == "speaker" else args[1]
        callbacks.append((kwargs["on_change"], kwargs["args"]))

    monkeypatch.setattr(local_editor.st, "selectbox", capture)
    monkeypatch.setattr(local_editor.st, "text_area", capture)
    monkeypatch.setattr(local_editor, "_merge_controls", lambda *args: None)
    monkeypatch.setattr(local_editor, "_split_controls", lambda *args: None)
    monkeypatch.setattr(local_editor.st, "rerun", lambda: None)
    local_editor._edit_row(ui, ref, dialogue, draft, 0, vars(dialogue.segments[0]),
                           vars(dialogue.segments[1]), None, dialogue.speakers)
    local_editor._structural_edit(ui, ref, draft, merge(dialogue, {}, 0, "B"))
    for callback, args in callbacks:
        callback(*args)
    assert draft.rev == 1
    assert materialize(dialogue, draft.changes).segments[0] == AlignedSegment(
        .25, 6, "B", "Раз два три четыре Пять шесть")
    assert store.draft(ref) == (1, draft.changes)
