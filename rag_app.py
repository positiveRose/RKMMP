"""Independent local Streamlit entry point for document search."""
import os
import sqlite3

import streamlit as st
from src.health import readiness
from src.observability import correlation, error_type, observe, start_metrics_server

from src.rag.documents import MAX_FILE
from src.rag.search import BM25, split_document
from src.rag.store import IndexChanged
from src.streamlit_auth import require_access
from src.ui_search import MAX_QUESTION_LENGTH, display_source, search
from src.workspaces import CONFIG, RagWorkspace


def demo():
    from src.rag.documents import load_document

    st.info("Демонстрация · синтетические данные · загрузки и генерация отключены")
    document = load_document("demo.txt", "Демонстрационный стенд открыт по будням.".encode())
    chunks = split_document(document, CONFIG)
    question = st.text_input("Поиск по синтетическому примеру")
    if question.strip():
        for result in BM25(chunks).search(question, 3):
            display_source(result.chunk)


def app():
    start_metrics_server(health=lambda:readiness("rag"))
    st.set_page_config(page_title="Поиск по документам")
    st.title("Поиск по документам")
    access = require_access(demo)
    try:
        with observe("store"):
            store = RagWorkspace(access)
            docs, archive = store.document_view()
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        st.error(f"Хранилище недоступно ({error_type(error)}).")
        return
    by_id = {doc.id: doc for doc in docs}
    snapshot = store.store.snapshot(docs)
    offered = st.session_state.get("offered_documents")
    st.session_state["offered_documents"] = snapshot
    offered_archive = st.session_state.get("offered_archive")
    st.session_state["offered_archive"] = archive
    stale = offered is not None and (offered != snapshot or offered_archive != archive)
    with st.expander(f"Документы ({len(docs)})"):
        if docs:
            for doc in docs:
                st.text(f"{doc.source or doc.name} · версия {doc.version[:12]}")
                if doc.aliases:
                    st.text("Подтверждённые форматы: " + ", ".join(doc.aliases))
        with st.form("documents"):
            target = st.selectbox("Документ для обновления или удаления", [None, *by_id],
                                  format_func=lambda key: "Новый документ" if key is None else
                                  f"{by_id[key].source or by_id[key].name} · {key[:10]}")
            upload = st.file_uploader("TXT, DOCX или Dialogue JSON", type=("txt", "docx", "json"),
                                      max_upload_size=MAX_FILE // 1024**2)
            put = st.form_submit_button("Индексировать")
            delete = st.form_submit_button("Удалить выбранный документ", disabled=not docs)
        if stale and (put or delete):
            st.session_state["document_conflict"] = True
        if st.session_state.get("document_conflict"):
            st.warning("Список документов изменился. Проверьте текущие версии перед повторным действием.")
            if st.button("Подтвердить список документов") and not stale:
                st.session_state.pop("document_conflict")
                st.rerun()
            return
        try:
            if put and upload is not None:
                with observe("import"):
                    _, outcome = store.put(upload.name, upload.getvalue(), target,
                                           by_id[target].version if target else None,
                                           expected_snapshot=snapshot, expected_archive=archive)
                st.session_state["notice"] = {"added": "Документ добавлен", "updated": "Документ обновлён",
                                              "duplicate": "Этот файл уже индексирован"}[outcome]
                st.rerun()
            if put and upload is None:
                st.info("Выберите файл для индексации.")
            if delete and target is not None:
                with observe("delete"):
                    removed = store.delete(target, by_id[target].version, expected_archive=archive)
                st.session_state["notice"] = "Документ удалён" if removed else "Документ изменён другим запросом."
                st.rerun()
            if delete and target is None:
                st.info("Выберите документ для удаления.")
        except IndexChanged:
            st.session_state["document_conflict"] = True
            st.rerun()
        except (ValueError, OSError, sqlite3.Error) as error:
            st.error(f"Операция с документом не выполнена ({error_type(error)}).")

    if notice := st.session_state.pop("notice", None):
        st.success(notice)
    e5_path = os.environ.get("RKMMP_RAG_E5")
    generator_port = os.environ.get("RKMMP_RAG_LLM_PORT", "8080")
    provider_name = os.environ.get("RKMMP_RAG_PROVIDER") or "local"
    with st.expander("Фильтры поиска"):
        scope_id = st.selectbox("Документ", [None, *by_id],
                                format_func=lambda key: "Все документы" if key is None else
                                f"{by_id[key].source or by_id[key].name} · {key[:10]}")
        scope_doc = by_id.get(scope_id)
        scope_version = (st.selectbox("Версия в поисковом индексе", [None, scope_doc.version]) if scope_doc else None)
        if scope_doc and st.checkbox("Показать сохранённые версии", key="show_versions"):
            try:
                versions = store.versions(scope_doc.id)
                archived = st.selectbox("Версия для просмотра", versions,
                                       format_func=lambda doc: doc.version[:12]) if versions else None
                if archived:
                    st.code(archived.text, language=None, wrap_lines=True)
            except (OSError, ValueError, sqlite3.Error):
                st.warning("Версии недоступны.")
        meetings = sorted({str(value) for doc in docs
                           if (value := doc.metadata.get("meeting_id", doc.source)) is not None})
        scope_meeting = st.selectbox("Встреча / источник", [None, *meetings])
        speakers = sorted({b.speaker for b in scope_doc.blocks if b.speaker is not None}) if scope_doc else []
        scope_speaker = st.selectbox("ID говорящего", [None, *speakers], disabled=not speakers)
        use_time = st.checkbox("Ограничить время реплик")
        interval = None
        if use_time:
            start = st.number_input("Начало, с", min_value=0.0, value=0.0)
            end = st.number_input("Конец, с", min_value=0.0, value=60.0)
            interval = (start, end)
    with st.form("search"):
        query = st.text_input("Вопрос", max_chars=MAX_QUESTION_LENGTH)
        method = st.selectbox("Метод поиска", ("BM25", "Dense", "Hybrid") if e5_path else ("BM25",))
        top_k = st.slider("Число результатов", 1, 10, 5)
        rebuild = st.checkbox("Переиндексировать E5 перед поиском", disabled=not e5_path)
        label = "DeepSeek" if provider_name == "deepseek" else "локальной моделью"
        ask = st.checkbox(f"Сгенерировать ответ {label}")
        consent = provider_name != "deepseek" or st.checkbox(
            "Разрешаю отправить вопрос и выбранные фрагменты в DeepSeek с учётом настроенного бюджета")
        submitted = st.form_submit_button("Найти")
    search_scope = (scope_id, scope_version, scope_meeting, scope_speaker, interval)
    if submitted:
        with correlation():
            st.session_state.pop("search_result", None)
            if stale:
                st.session_state["document_conflict"] = True
                st.rerun()
            elif not query.strip():
                st.info("Введите вопрос.")
            else:
                try:
                    snapshot, hits, answer, context, generation_error = search(
                        store, query, method, top_k, search_scope, rebuild, e5_path, ask,
                        provider_name, generator_port, consent, expected_snapshot=snapshot)
                    st.session_state["search_result"] = (snapshot, search_scope, hits, answer, context, generation_error)
                except (ImportError, ValueError, OSError, RuntimeError, sqlite3.Error) as error:
                    st.error(f"Поиск не выполнен ({error_type(error)}).")
    result = st.session_state.get("search_result")
    if result:
        try:
            store.verify(result[0])
        except (OSError, ValueError, sqlite3.Error):
            st.session_state.pop("search_result", None)
            result = None
    if result and result[:2] == (snapshot, search_scope):
        _, _, hits, answer, context, generation_error = result
        if generation_error:
            st.error(f"Генерация недоступна: {generation_error}")
        if answer:
            st.subheader({"answered": "Ответ", "partial": "Частичный ответ", "insufficient": "Недостаточно данных",
                          "ambiguous": "Требуется уточнение", "conflicting": "Противоречащие сведения"}[answer.status])
            st.text(answer.text)
            for source_id, source in context.sources.items():
                if source in answer.sources:
                    st.markdown(f"[{source_id}](#citation-{source_id})")
                    st.subheader(f"Источник {source_id}", anchor=f"citation-{source_id}")
                    with st.expander(f"{source.name} · {source_id}"):
                        display_source(source, source_id)
            if context.exclusions:
                st.caption(f"Фрагментов вне контекста модели — {len(context.exclusions)}.")
        if not hits:
            st.info("Фрагменты не найдены.")
        else:
            st.subheader("Найденные фрагменты")
            for rank, hit in enumerate(hits, 1):
                with st.expander(f"{rank}. {hit.chunk.name} · {hit.chunk.start}–{hit.chunk.end}", expanded=True):
                    display_source(hit.chunk)


if __name__ == "__main__":
    app()
