"""Manual dialogue edits using the Local workspace's optimistic draft revisions."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from html import escape
import re
import sqlite3

import streamlit as st

from src.access import ID
from src.document_export import timestamp
from src.rag.store import IndexChanged
from src.models import AlignedSegment, Dialogue
from src.observability import observe
from src.ui_audio import local_downloads, edited_dialogue

MAX_UNDO = 20
PAGE_SIZE = 50
PALETTE = ("#007e91", "#a24db8", "#c56c00", "#24734c", "#b54360", "#4763b5")
UNKNOWN = "Не определён"
ERRORS = (OSError, sqlite3.Error, ValueError, RuntimeError)


def _recording_id(ref, data):
    job = ref if ID.fullmatch(ref) else data.metadata.get("local_recording")
    if job is not None and (not isinstance(job, str) or not ID.fullmatch(job)):
        raise ValueError("Некорректная связь с записью.")
    return job


def _catalog(store, wanted):
    """Reuse only version headings. Edits and exports always reload the full dialogue."""
    store.access.principal()
    with store.lock:
        cache = store._version_cache
        refs = set(wanted)
        refs.update(store.audio._manual_results())
        for ref in list(cache):
            if ref not in refs:
                cache.pop(ref)
        groups = defaultdict(list)
        for ref in refs:
            try:
                info = store.audio._file(ref, "json").stat()
                stamp = (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                if ref not in cache or cache[ref][0] != stamp:
                    data = store.audio.result(ref)
                    job = _recording_id(ref, data)
                    if ID.fullmatch(ref):
                        created = datetime.fromisoformat(data.processed_at).astimezone().replace(tzinfo=None)
                    else:
                        _, day, clock, _ = ref.rsplit("_", 3)
                        created = datetime.strptime(day + clock, "%Y%m%d%H%M%S")
                    cache[ref] = stamp, job, created, data.source
                _, job, created, source = cache[ref]
                groups[job or ref].append((not ID.fullmatch(ref), created, stamp[2], ref, source))
            except (ValueError, KeyError, TypeError, FileNotFoundError):
                if ref in wanted:
                    raise
        labels = {}
        related = {}
        for job, group in groups.items():
            first = 2 if job not in refs else 1
            related[job] = []
            for number, (_, date, _, ref, source) in enumerate(sorted(group), first):
                labels[ref] = f"{source} · Версия {number} · {date:%d.%m.%Y %H:%M:%S}"
                related[job].append(ref)
        # Streamlit resolves its selection from the formatted string. Keep
        # identical source names and timestamps distinguishable without hashes.
        duplicate = Counter(labels.values())
        numbers = Counter()
        for ref in sorted(labels):
            label = labels[ref]
            if duplicate[label] > 1:
                numbers[label] += 1
                labels[ref] = f"{label} · Запись {numbers[label]}"
        return labels, related


def version_labels(store, choices):
    """Number versions within the same recording, never by filename alone."""
    labels, _ = _catalog(store, choices)
    return {ref: labels[ref] for ref in choices}


def _rows(data, draft):
    if "layout" in draft:
        return draft["layout"]
    return [_edited_row(vars(segment), **draft.get(str(i), {})) for i, segment in enumerate(data.segments)]


def _origins(data, draft):
    return draft.get("origins") or data.metadata.get("local_origins") or [[i] for i in range(len(data.segments))]


def _checked(data, draft):
    return draft.get("checked", data.metadata.get("local_checked", []))


def _names(data, draft):
    return {**data.speakers, **draft.get("names", {})}


def _edited_row(row, **changes):
    updated = {**row, **changes}
    if row["speaker"] != updated["speaker"]:
        updated["uncertain"] = updated["speaker"] is None
    if row["speaker"] != updated["speaker"] or row["text"] != updated["text"]:
        updated["words"] = []
    return updated


def change(data, draft, index, **changes):
    rows = _rows(data, draft)
    if not 0 <= index < len(rows):
        raise ValueError("Нет такой реплики.")
    row = rows[index]
    if "speaker" in changes and changes["speaker"] is not None and changes["speaker"] not in data.speakers:
        raise ValueError("Неизвестный говорящий")
    if row == {**row, **changes}:
        return draft
    result = {**draft, "checked": [i for i in _checked(data, draft) if i != index]}
    if "layout" in draft:
        result["layout"] = [*rows[:index], _edited_row(row, **changes), *rows[index + 1:]]
    else:
        result[str(index)] = {**draft.get(str(index), {}), **changes}
    return result


def _replace_rows(data, draft, index, count, new, origins):
    rows = _rows(data, draft)
    old = _origins(data, draft)
    if len(old) != len(rows):
        raise ValueError("Несовместимые связи с исходными репликами")
    checked = [i if i < index else i + len(new) - count for i in _checked(data, draft)
               if i < index or i >= index + count]
    result = {k: v for k, v in draft.items() if not k.isdecimal()}
    return {**result, "layout": [*rows[:index], *new, *rows[index + count:]],
            "origins": [*old[:index], *origins, *old[index + count:]], "checked": checked}


def split(data, draft, index, word, boundary, left, right):
    """The user chooses both the text break and the corresponding time."""
    rows = _rows(data, draft)
    if not 0 <= index < len(rows):
        raise ValueError("Нет такой реплики.")
    row = rows[index]
    tokens = list(re.finditer(r"\S+", row["text"]))
    if not 0 < word < len(tokens) or not row["start"] < boundary < min(row["end"], data.duration):
        raise ValueError("Укажите границу между словами внутри реплики.")
    start = tokens[word].start()
    # Keep line breaks and intentional spacing when the two parts are joined again.
    left_text = row["text"][:start]
    if left_text.endswith(" ") and not left_text[-2].isspace():
        left_text = left_text[:-1]
    options = (None, *data.speakers)
    if left not in options or right not in options:
        raise ValueError("Неизвестный говорящий")
    parts = []
    for text, begin, end, speaker in ((left_text, row["start"], boundary, left),
                                     (row["text"][start:], boundary, row["end"], right)):
        uncertain = speaker is None or (row["uncertain"] and row["speaker"] == speaker)
        overlaps = row["overlapping_speakers"]
        if data.overlaps:
            overlaps = sorted({voice for item in data.overlaps if item["start"] < end and item["end"] > begin
                               for voice in item["speakers"]})
        part = dict(row, start=begin, end=end, speaker=speaker, text=text, words=[], uncertain=uncertain,
                    overlapping_speakers=overlaps)
        parts.append(part)
    origin = _origins(data, draft)[index]
    return _replace_rows(data, draft, index, 1, parts, [origin, origin])


def merge(data, draft, index, speaker):
    rows = _rows(data, draft)
    if not 0 <= index < len(rows) - 1:
        raise ValueError("Нет следующей реплики.")
    first, second = rows[index:index + 2]
    if speaker is not None and speaker not in data.speakers:
        raise ValueError("Неизвестный говорящий")
    if first["speaker"] != second["speaker"] and speaker is None:
        raise ValueError("Выберите говорящего объединённой реплики.")
    if not first["text"].strip() or not second["text"].strip():
        raise ValueError("Сначала заполните обе реплики.")
    separator = "" if first["text"][-1].isspace() or second["text"][0].isspace() else " "
    combined = dict(first, start=min(first["start"], second["start"]), end=max(first["end"], second["end"]),
                    text=first["text"] + separator + second["text"], words=[],
                    overlapping_speakers=sorted(set(first["overlapping_speakers"] + second["overlapping_speakers"])),
                    speaker=speaker, uncertain=speaker is None or any(
                        row["speaker"] == speaker and row["uncertain"] for row in (first, second)))
    origins = _origins(data, draft)
    sources = list(dict.fromkeys(origins[index] + origins[index + 1]))
    return _replace_rows(data, draft, index, 2, [combined], [sources])


def materialize(data, draft):
    """Export a new schema-v1 Dialogue while retaining unedited acoustic metadata."""
    rows = _rows(data, draft)
    if not all(row["text"].strip() for row in rows):
        raise ValueError("Заполните пустые реплики.")
    if "layout" in draft:
        result = replace(data, segments=[AlignedSegment(**row) for row in rows],
                         speakers=dict(data.speakers), metadata={**data.metadata, "manual_edits": True})
    else:
        result = edited_dialogue(data.to_dict(), rows)
    result.speakers.update(draft.get("names", {}))
    if "origins" in draft:
        result.metadata["local_origins"] = draft["origins"]
    if "checked" in draft:
        result.metadata["local_checked"] = draft["checked"]
    if "intervals" in draft:
        result.metadata["local_checked_intervals"] = draft["intervals"]
    if "restored_from" in draft:
        result.metadata["local_restored_from"] = draft["restored_from"]
    return result


def current_segments(store, ref, data, *, session_draft=None):
    if session_draft is None:
        _, draft = store.draft(ref)
    else:
        draft = session_draft.changes
    if not draft:
        return data.segments
    return [AlignedSegment(**{**row, "text": row["text"] if row["text"].strip() else "…"})
            for row in _rows(data, draft)]


@dataclass
class Draft:
    """Transient undo and redo stacks. Only the current draft is written to SQLite."""
    rev: int
    changes: dict
    undo: list = field(default_factory=list)
    redo: list = field(default_factory=list)
    failed: bool = False
    epoch: int = 0

    def record(self, store, ref, changes):
        if changes == self.changes:
            return
        self.undo = [*self.undo[-MAX_UNDO + 1:], self.changes]
        self.redo.clear()
        self.changes = changes
        self.flush(store, ref)

    def flush(self, store, ref):
        try:
            self.rev = store.save_draft(ref, self.rev, self.changes)
            self.failed = False
        except ERRORS:
            self.failed = True

    def move(self, store, ref, *, redo=False):
        source, target = (self.redo, self.undo) if redo else (self.undo, self.redo)
        target.append(self.changes)
        self.changes = source.pop()
        self.epoch += 1
        self.flush(store, ref)


def seek(ui, start, index=None):
    ui.state.seek = start
    ui.state.seek_index = index
    ui.state.seek_revision = ui.state.get("seek_revision", 0) + 1
    st.rerun()


def _version_panel(ui, ref, data, draft):
    job = ui.store.job(ref, data)
    if not job:
        return
    with st.expander("Версии и сравнение"):
        labels, related = _catalog(ui.store, [job.id, ref])
        refs = related[job.id]
        if len(refs) < 2:
            st.caption("Пока доступна только исходная версия.")
            return
        target = st.selectbox("Другая версия", [r for r in refs if r != ref],
                              format_func=labels.__getitem__, key="compare_" + ref)
        other = ui.audio.result(target)
        if ui.store.job(target, other) != job:
            raise ValueError("Разные записи")
        open_version, restore = st.columns(2)
        editing = ui.state.get("draft_" + ref + "_editing") is not None
        if open_version.button("Открыть эту версию", disabled=editing):
            ui.state.pop("selected_version", None)
            ui.state.selected_ref = target
            seek(ui, 0)
        blocked = editing or bool(draft.changes) or draft.failed
        with restore.popover("Восстановить как новую", disabled=blocked):
            st.caption("Обе сохранённые версии останутся в библиотеке.")
            if st.button("Подтвердить восстановление", disabled=blocked) and not blocked:
                restored = {"layout": [asdict(s) for s in other.segments], "names": other.speakers,
                            "origins": _origins(other, {}), "checked": _checked(other, {}),
                            "intervals": other.metadata.get("local_checked_intervals", []),
                            "restored_from": target}
                draft.record(ui.store, ref, restored)
                if not draft.failed:
                    _save(ui, ref, data, draft)
                st.rerun()
        if draft.changes:
            st.caption("Сравнение сохранённых версий. Сохраните или отмените правки для восстановления.")
        left, right = st.columns(2)
        left.text(labels[ref])
        right.text(labels[target])
        changes = []
        for i in range(max(len(data.segments), len(other.segments))):
            a = _summary(data, i)
            b = _summary(other, i)
            if a != b:
                changes.append((i, a, b))
        st.caption(f"Различающихся строк по порядку реплик: {len(changes)}")
        offset = _page(len(changes), "Страница сравнения", "diff_" + ref)
        for i, a, b in changes[offset:offset + PAGE_SIZE]:
            st.caption(f"Реплика {i + 1}")
            col1, col2 = st.columns(2)
            col1.text(a)
            col2.text(b)


def _summary(data, index):
    if index >= len(data.segments):
        return "—"
    segment = data.segments[index]
    name = data.speakers.get(segment.speaker, UNKNOWN)
    if segment.speaker is not None:
        name += f" · Голос {list(data.speakers).index(segment.speaker) + 1}"
    flags = []
    if segment.uncertain:
        flags.append("Неуверенно")
    if index in _checked(data, {}):
        flags.append("Проверено")
    if segment.overlapping_speakers:
        flags.append("Перекрытие")
    if flags:
        name += " · " + " · ".join(flags)
    return f"{timestamp(segment.start)} – {timestamp(segment.end)} · {name}\n{segment.text}"


def _save(ui, ref, data, draft):
    if ui.state.get("draft_" + ref + "_editing") is not None:
        raise ValueError("Завершите редактирование перед сохранением")
    dialogue = materialize(data, draft.changes)
    with observe("manual_export"):
        saved = ui.store.publish(ref, dialogue, draft.rev)
    ui.state.pop("draft_" + ref, None)
    ui.state.pop("selected_version", None)
    ui.state.update(selected_ref=saved, notice="Сохранена новая версия.")
    seek(ui, 0)


def _actions(ui, ref, data, draft):
    save, export, index, search = st.columns(4)
    # Clicking a button can reach Streamlit before the text area's blur event.
    # Do not publish and clear the draft while an editor still owns pending input.
    editing = ui.state.get("draft_" + ref + "_editing") is not None
    if editing:
        save.caption("Завершите правку кнопкой «Готово» перед сохранением версии.")
    if save.button("Сохранить новую версию", type="primary", disabled=editing or not draft.changes or draft.failed):
        try:
            _save(ui, ref, data, draft)
        except ValueError:
            st.warning("Проверьте текст реплик и черновик. Сохранение не завершено.")
    with export.popover("Скачать версию", on_change="rerun") as menu:
        if draft.changes:
            st.caption("Экспортируется сохранённая версия без черновика.")
        if menu.open:
            local_downloads(ui.audio, ref)
    # A rerun of an old transcript must not silently approve newer index contents.
    offered_ref, offered = ui.state.get("editor_index_offer", (None, None))
    if offered_ref != ref:
        docs, revision = ui.store.rag.document_view()
        offered = ui.store.rag.store.snapshot(docs)
        ui.state.editor_index_offer = (ref, offered)
        ui.state.editor_index_revision = revision
        ui.state.pop("editor_index_conflict", None)
    conflict = ui.state.get("editor_index_conflict") == ref
    if conflict:
        index.warning("База знаний изменилась. Проверьте текущий источник в разделе «Документы». "
                      "Повторное добавление заменит текущую версию в поиске.")
        if index.button("Подтвердить проверку источника"):
            ui.state.pop("editor_index_conflict")
            st.rerun()
    can_index = not (editing or draft.changes or draft.failed or conflict)
    if index.button("Добавить в базу знаний", disabled=not can_index) and can_index:
        from src.rag.documents import MAX_FILE
        if len(ui.audio.read(ref, "json")) > MAX_FILE:
            st.warning("Для индексации нужен JSON до 8 МиБ. Экспорт по-прежнему доступен.")
            return
        try:
            with observe("import"):
                doc, outcome = ui.store.index(ref, expected_snapshot=offered,
                                              expected_archive=ui.state.editor_index_revision)
        except IndexChanged:
            docs, revision = ui.store.rag.document_view()
            ui.state.editor_index_offer = (ref, ui.store.rag.store.snapshot(docs))
            ui.state.editor_index_revision = revision
            ui.state.editor_index_conflict = ref
            st.rerun()
        # Only the committed version is known here. A fresh read can include a concurrent update.
        indexed = dict(offered)
        indexed[doc.id] = doc.version
        ui.state.editor_index_offer = (ref, sorted(indexed.items()))
        ui.state.editor_index_revision += 1
        ui.state.notice = {"added": "Расшифровка добавлена.", "updated": "Индекс обновлён.",
                           "duplicate": "Эта версия уже в базе знаний."}[outcome]
        ui.state["document_scope"] = doc.id
        ui.state.pop("result", None)
        ui.state.pop("last_scope", None)
        st.rerun()
    if search.button("Перейти к вопросам"):
        ui.go("questions")


def _page(total, label, key, *, locked=None):
    pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
    if pages < 2:
        return 0
    if locked is not None:
        st.session_state[key] = locked // PAGE_SIZE + 1
    if not 1 <= st.session_state.get(key, 0) <= pages:
        st.session_state[key] = 1
    left, direct, right, summary = st.columns([1, 2, 1, 5], vertical_alignment="center")
    left.button("‹", key=key + "_prev", help="Предыдущая страница", disabled=locked is not None or st.session_state[key] == 1,
                on_click=lambda: st.session_state.update({key: st.session_state[key] - 1}))
    number = direct.number_input(label, 1, pages, key=key, label_visibility="collapsed", disabled=locked is not None)
    right.button("›", key=key + "_next", help="Следующая страница", disabled=locked is not None or number == pages,
                 on_click=lambda: st.session_state.update({key: st.session_state[key] + 1}))
    summary.caption(f"Страница {number} из {pages}")
    return (number - 1) * PAGE_SIZE


def _history(ui, ref, draft):
    base = "draft_" + ref
    undo, redo, discard, rename = st.columns([1, 1, 2, 3])
    if undo.button("Отменить", icon=":material/undo:", disabled=not draft.undo or draft.failed):
        draft.move(ui.store, ref)
        ui.state.pop(base + "_editing", None)
        st.rerun()
    if redo.button("Повторить", icon=":material/redo:", disabled=not draft.redo or draft.failed):
        draft.move(ui.store, ref, redo=True)
        ui.state.pop(base + "_editing", None)
        st.rerun()
    with discard.popover("Сбросить правки", disabled=not draft.changes or draft.failed):
        st.warning("Удалить несохранённые изменения этой версии? Сохранённая версия останется.")
        if st.button("Подтвердить сброс"):
            draft.record(ui.store, ref, {})
            if not draft.failed:
                draft.undo.clear()
                draft.redo.clear()
                ui.state.pop(base + "_editing", None)
            draft.epoch += 1
            st.rerun()
    return rename


def _rename(ui, ref, data, draft, column):
    names = _names(data, draft.changes)
    with column.popover("Переименовать говорящего", disabled=not names or draft.failed):
        voice = st.selectbox("Говорящий для переименования", list(names), format_func=names.get)
        if voice:
            label = st.text_input("Имя во всей расшифровке", value=names[voice], max_chars=64,
                                  key=f"{ref}_name_{voice}_{draft.epoch}").strip()
            if st.button("Применить имя", disabled=not label):
                reserved = {UNKNOWN.casefold(), "все", "все говорящие", "unknown"}
                if label.casefold() in reserved or any(
                        label.casefold() == name.strip().casefold() for key, name in names.items() if key != voice):
                    st.warning("Выберите другое имя, чтобы различать говорящих.")
                elif names[voice] != label:
                    draft.record(ui.store, ref, {**draft.changes, "names": {**draft.changes.get("names", {}),
                                                                            voice: label}})
                    st.rerun()


def _split_controls(ui, ref, data, draft, index, row, position, names, key):
    words = row["text"].split()
    if len(words) < 2:
        st.caption("Для разделения нужны хотя бы два слова.")
        return
    options = [None, *names]
    index_of = options.index(row["speaker"])
    word = st.selectbox("Разделить после слова", range(1, len(words)), key=key + "_word",
                        format_func=lambda i: f"{i}. {words[i - 1]} │ {words[i]}")
    left, right = st.columns(2)
    first = left.selectbox("Говорящий первой части", options, index_of, key=key + "_first",
                           format_func=lambda x: names.get(x, UNKNOWN))
    second = right.selectbox("Говорящий второй части", options, index_of, key=key + "_second",
                             format_func=lambda x: names.get(x, UNKNOWN))
    valid_position = position is not None and row["start"] < position < min(row["end"], data.duration)
    time_key = key + "_boundary"
    if st.button("Взять время с плеера", key=key + "_take", disabled=not valid_position):
        ui.state[time_key] = round(position, 3)
    boundary = st.number_input("Граница в секундах от начала записи", value=None, step=.001, format="%.3f",
                               key=time_key, help="Укажите время вручную или отметьте позицию на плеере.")
    st.caption("Проверьте границу на слух. Время между словами не рассчитывается автоматически.")
    if st.button("Подтвердить разделение", key=key + "_split", disabled=boundary is None or draft.failed):
        try:
            changes = split(data, draft.changes, index, word, boundary, first, second)
        except ValueError:
            st.warning("Граница должна быть внутри реплики.")
        else:
            _structural_edit(ui, ref, draft, changes)


def _merge_controls(ui, ref, data, draft, index, row, following, names, key):
    if following is None:
        st.caption("Для объединения обе соседние реплики должны быть на этой странице.")
        return
    st.caption(f"Следующая реплика · {timestamp(following['start'])} · {names.get(following['speaker'], UNKNOWN)}")
    st.text(following["text"])
    options = [None, *names]
    same = row["speaker"] == following["speaker"]
    speaker = st.selectbox("Говорящий объединённой реплики", options if same else list(names),
                           index=options.index(row["speaker"]) if same else None,
                           key=key + "_merge_speaker", placeholder="Выберите говорящего",
                           format_func=lambda x: names.get(x, UNKNOWN))
    empty = not row["text"].strip() or not following["text"].strip()
    if empty:
        st.warning("Сначала заполните обе реплики.")
    if st.button("Подтвердить объединение", key=key + "_merge",
                 disabled=draft.failed or empty or (speaker is None and not same)):
        _structural_edit(ui, ref, draft, merge(data, draft.changes, index, speaker))


def _structural_edit(ui, ref, draft, changes):
    draft.record(ui.store, ref, changes)
    draft.epoch += 1
    ui.state.pop("draft_" + ref + "_editing", None)
    st.rerun()


def _edit_row(ui, ref, data, draft, index, row, following, position, names):
    epoch = draft.epoch
    key = f"draft_{ref}_{index}_{epoch}"
    options = [None, *names]

    def changed(field, key):
        # A late blur event can arrive after a merge, split, undo or redo.
        # Its widget still contains the previous row's text and speaker.
        if draft.epoch != epoch:
            return
        draft.record(ui.store, ref, change(data, draft.changes, index, **{field: ui.state[key]}))

    with st.container(border=True):
        st.selectbox("Говорящий реплики", options, index=options.index(row["speaker"]),
                     format_func=lambda x: names.get(x, UNKNOWN), key=key + "_speaker",
                     on_change=changed, args=("speaker", key + "_speaker"))
        st.text_area("Текст реплики", row["text"], key=key + "_text", on_change=changed,
                     args=("text", key + "_text"))
        left, right, done = st.columns(3)
        with left.popover("Разделить"):
            _split_controls(ui, ref, data, draft, index, row, position, names, key)
        with right.popover("Объединить со следующей", disabled=following is None):
            _merge_controls(ui, ref, data, draft, index, row, following, names, key)
        if done.button("Готово", key=key + "_done"):
            ui.state.pop("draft_" + ref + "_editing", None)
            st.rerun()


def _review(ui, ref, data, draft, index):
    checked = set(_checked(data, draft.changes))
    checked.symmetric_difference_update([index])
    draft.record(ui.store, ref, {**draft.changes, "checked": sorted(checked)})
    st.rerun()


def _intervals(data):
    intervals = set()
    for key in ("alignment_diagnostics", "possible_speech_without_asr"):
        for item in data.metadata.get(key, []):
            start, end = item.get("start"), item.get("end")
            if type(start) in (float, int) and type(end) in (float, int) and 0 <= start < end <= data.duration:
                intervals.add((start, end))
    # Append new overlap intervals after the legacy list to preserve saved review indices.
    overlaps = {(item["start"], item["end"]) for item in data.overlaps
                if 0 <= item["start"] < item["end"] <= data.duration}
    return sorted(intervals) + sorted(overlaps - intervals)


def _diagnostics(ui, ref, data, playable, draft, rows):
    intervals = _intervals(data)
    uncertain = sum(row["uncertain"] or row["speaker"] is None for row in rows)
    if not intervals and not uncertain:
        return
    with st.expander(f"Проверка · неуверенных назначений: {uncertain} · интервалов: {len(intervals)}"):
        st.caption("Интервалы требуют прослушивания. Отсутствие текста само по себе не доказывает пропуск речи.")
        if uncertain and st.button("Показать неуверенные реплики"):
            ui.state["draft_" + ref + "_uncertain"] = True
            ui.state["draft_" + ref + "_filter"] = "all"
            ui.state["draft_" + ref + "_search"] = ""
            st.rerun()
        done = draft.changes.get("intervals", data.metadata.get("local_checked_intervals", []))
        offset = _page(len(intervals), "Страница интервалов", f"intervals_{ref}")
        for i, (start, end) in enumerate(intervals[offset:offset + PAGE_SIZE], offset):
            left, right = st.columns(2)
            label = f"{timestamp(start)} – {timestamp(end)}"
            if playable:
                if left.button(label, key=f"interval_{i}", help="Перейти к интервалу"):
                    seek(ui, start)
            else:
                left.text(label)
            marked = i in done
            if right.button("Снять отметку" if marked else "Отметить проверенным",
                            key=f"check_interval_{i}", disabled=draft.failed):
                draft.record(ui.store, ref, {**draft.changes, "intervals": sorted(set(done) ^ {i})})
                st.rerun()


def _display(ui, ref, data, draft, rows, playable, position):
    base = "draft_" + ref
    names = _names(data, draft.changes)
    colors = {voice: PALETTE[i % len(PALETTE)] for i, voice in enumerate(names)}
    checked = set(_checked(data, draft.changes))
    left, middle, right = st.columns([3, 2, 2])
    query = left.text_input("Найти в расшифровке", key=base + "_search").strip().casefold()
    filter_by = middle.selectbox("Говорящий", ["all", None, *names], key=base + "_filter",
                                 format_func=lambda v: "Все" if v == "all" else names.get(v, UNKNOWN))
    uncertain = right.checkbox("Только неуверенные", key=base + "_uncertain")
    editing = ui.state.get(base + "_editing")
    visible = [i for i, row in enumerate(rows)
               if (filter_by == "all" or filter_by == row["speaker"]) and query in row["text"].casefold()
               and (not uncertain or row["speaker"] is None or row["uncertain"])]
    if editing is not None and 0 <= editing < len(rows) and editing not in visible:
        visible.append(editing)
        visible.sort()
    st.caption(f"Реплик {len(visible)} из {len(rows)} · Проверено вручную: {len(checked)}. "
               "Правки сохраняются после выхода из поля.")
    if not visible:
        st.info("Реплик по этим условиям нет.")
        return
    locked = visible.index(editing) if editing in visible else None
    page_key = f"{base}_page_{len(visible)}"
    filters = (query, filter_by, uncertain)
    if ui.state.get(base + "_filters") != filters:
        ui.state[base + "_filters"] = filters
        ui.state.pop(page_key, None)
    offset = _page(len(visible), "Страница реплик", page_key, locked=locked)
    if locked is not None and len(visible) > PAGE_SIZE:
        st.info("Завершите редактирование перед переходом на другую страницу.")
    shown = visible[offset:offset + PAGE_SIZE]
    for i in shown:
        row = rows[i]
        voice = row["speaker"]
        clock, content, controls = st.columns([2.5, 5.5, 2], vertical_alignment="top")
        label = timestamp(row["start"]) + " – " + timestamp(row["end"])
        if playable:
            if clock.button(label, key=f"seek_{i}", help="Перейти к фрагменту", type="tertiary"):
                seek(ui, row["start"], i)
        else:
            clock.caption(label)
        color = colors.get(voice, "#81818a")
        name = escape(names.get(voice, UNKNOWN))
        clock.html(f'<span style="border-left:4px solid {color};padding-left:.5rem;'
                   f'overflow-wrap:anywhere;font-weight:600">{name}</span>')
        if row["overlapping_speakers"]:
            clock.caption("Перекрытие")
        if voice is None or row["uncertain"]:
            clock.caption("Неуверенно")
        if i in checked:
            clock.caption("Проверено")
        content.text(row["text"])
        change_col, check_col = controls.columns(2, gap=None)
        if change_col.button("Изменить", key=f"edit_{i}", help="Изменить реплику", type="tertiary",
                             disabled=editing is not None):
            ui.state[base + "_editing"] = i
            st.rerun()
        if check_col.button("Снять" if i in checked else "Проверить", key=f"check_{i}", type="tertiary", disabled=draft.failed,
                           help="Снять отметку" if i in checked else "Отметить проверенной"):
            _review(ui, ref, data, draft, i)
        if editing == i:
            following = rows[i + 1] if i + 1 in shown else None
            _edit_row(ui, ref, data, draft, i, row, following, position, names)


def edit(ui, ref, data, playable, *, position=None):
    st.markdown("""
        <style>
        [data-testid="stMainBlockContainer"] {max-width: 1440px !important; width: 100% !important}
        [class*="st-key-seek_"] button p {font-variant-numeric: tabular-nums; white-space: normal;
          overflow: visible; text-overflow: unset; font-size: .82rem}
        [class*="st-key-seek_"] button {max-width: 100%; padding-inline: 0}
        [data-testid="stHorizontalBlock"]:has([class*="st-key-seek_"] button[aria-current="true"]) {
          background: var(--secondary-background-color); box-shadow: inset 4px 0 var(--primary-color);
          border-radius: .4rem;
        }
        [class*="st-key-seek_"] button[aria-current="true"] p {font-weight: 700}
        [data-testid="stHorizontalBlock"]:has([class*="st-key-edit_"]) {gap: .6rem}
        [data-testid="stColumn"]:has([class*="st-key-seek_"]) [data-testid="stVerticalBlock"] {gap: .1rem}
        [data-testid="stColumn"]:has([class*="st-key-edit_"]) [data-testid="stColumn"] {min-width: 0}
        [data-testid="stColumn"]:has([class*="st-key-edit_"]) [data-testid="stHorizontalBlock"] {flex-wrap: nowrap}
        [data-testid="stColumn"]:has([class*="st-key-edit_"]) button {padding-inline: .25rem; min-width: 1.8rem}
        [data-testid="stColumn"]:has([class*="st-key-edit_"]) button p {font-size: .85rem; white-space: normal}
        @media (max-width: 1100px) {
           [data-testid="stColumn"]:has([class*="st-key-edit_"]) [data-testid="stHorizontalBlock"] {
               flex-direction: column; gap: .25rem
           }
        }
        @media (max-width: 650px) {
           [data-testid="stHorizontalBlock"]:has([class*="st-key-edit_"]) {flex-wrap: wrap}
           [data-testid="stHorizontalBlock"]:has([data-testid="stHorizontalBlock"] [class*="st-key-edit_"]) > [data-testid="stColumn"] {
               min-width: 100%; max-width: 100%; flex-basis: 100%
           }
           [data-testid="stColumn"]:has([class*="st-key-edit_"]) [data-testid="stHorizontalBlock"] {width: 12rem; max-width: 100%; flex-direction: row}
           [data-testid="stColumn"]:has([class*="st-key-seek_"]) [data-testid="stVerticalBlock"] {gap: .15rem}
        }
        [data-testid="stText"] {max-width: 86ch; overflow-wrap: anywhere}
        @media(min-width: 800px) {
            [data-testid="stButton"] button[kind="tertiary"] {min-height: 2rem; padding: .2rem .4rem}
        }
        </style>""", unsafe_allow_html=True)
    base = "draft_" + ref
    rev, changes = ui.store.draft(ref)
    if base not in ui.state:
        ui.state[base] = Draft(rev, changes)
    draft = ui.state[base]
    if rev != draft.rev:
        st.warning("Черновик изменён в другой вкладке. Скопируйте свои правки перед обновлением.")
        for voice, name in draft.changes.get("names", {}).items():
            st.text(name)
        for i, row in enumerate(_rows(data, draft.changes)):
            if str(i) in draft.changes or "layout" in draft.changes:
                st.text(f"Реплика {i + 1} · {timestamp(row['start'])} · "
                        f"{_names(data, draft.changes).get(row['speaker'], UNKNOWN)}")
                st.code(row["text"], language=None, wrap_lines=True)
        if st.button("Загрузить сохранённый черновик"):
            ui.state[base] = Draft(rev, changes, epoch=draft.epoch + 1)
            ui.state.pop(base + "_editing", None)
            st.rerun()
        return
    if draft.failed:
        st.error("Черновик не сохранён. Проверьте свободное место и повторите запись до ухода со страницы.")
        with st.expander("Скопировать правки перед выходом"):
            for row in _rows(data, draft.changes):
                st.text(f"{timestamp(row['start'])} · {_names(data, draft.changes).get(row['speaker'], UNKNOWN)}")
                st.code(row["text"], language=None, wrap_lines=True)
        if st.button("Повторить запись черновика"):
            draft.flush(ui.store, ref)
            st.rerun()
    if draft.changes:
        st.warning("Есть несохранённые изменения. Для экспорта и поиска сохраните новую версию.")
    _actions(ui, ref, data, draft)
    _version_panel(ui, ref, data, draft)
    rows = _rows(data, draft.changes)
    if not rows:
        st.info("Реплик с временными метками нет.")
        return
    _rename(ui, ref, data, draft, _history(ui, ref, draft))
    _diagnostics(ui, ref, data, playable, draft, rows)
    _display(ui, ref, data, draft, rows, playable, position)
