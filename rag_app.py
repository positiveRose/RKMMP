"""Independent local Streamlit entry point for document search."""
from pathlib import Path
import os
import sqlite3

import streamlit as st
from config import AI_STORAGE, project_path
from src.observability import error_type, observe, observe_retrieval, start_metrics_server

from src.rag.answers import AnswerGenerator, LlamaServer
from src.rag.deepseek import DeepSeek, DeepSeekBackend, DeepSeekError, MODEL
from src.rag.documents import MAX_FILE, load_document
from src.rag.external_budget import Ledger, Policy
from src.rag.search import BM25, ChunkConfig, Dense, Hybrid, SearchFilter, split_document
from src.rag.store import Store

CONFIG = ChunkConfig("C1", 64, 12)


@st.cache_resource(max_entries=8)
def cached_lexical(documents):
    chunks = [chunk for doc in documents for chunk in split_document(doc, CONFIG)]
    return chunks, BM25(chunks)


@st.cache_resource(max_entries=2)
def cached_e5(path, device, revision):
    from src.rag.embeddings import E5
    if Path(path).name != revision:
        raise ValueError("Несовместимая ревизия E5")
    return E5(path, device)


@st.cache_resource(max_entries=2)
def cached_generator(port):
    return AnswerGenerator(LlamaServer(port))


def deepseek_generator():
    DeepSeek.require_key()
    policy_path = os.environ.get("RKMMP_DEEPSEEK_POLICY")
    ledger_path = os.environ.get("RKMMP_DEEPSEEK_LEDGER")
    if not policy_path or not ledger_path:
        raise ValueError("Укажите файл согласованных лимитов и путь общего журнала DeepSeek")
    policy = Policy.from_file(project_path(policy_path))
    client = DeepSeek(Ledger(project_path(ledger_path), policy), os.environ.get("RKMMP_RAG_MODEL", MODEL))
    return AnswerGenerator(DeepSeekBackend(client, "streamlit-grounded-v1"), client.max_output)


def display_source(chunk, source_id=None):
    if source_id is None:
        st.subheader(f"Фрагмент {chunk.id[:10]}", anchor=f"source-{chunk.id}")
    st.text(f"{chunk.name} · символы {chunk.start}–{chunk.end}")
    st.text(f"Document ID: {chunk.document_id}\nВерсия: {chunk.version}\nChunk ID: {chunk.id}")
    for block in chunk.blocks:
        if block.speaker is None:
            continue
        label = "UNKNOWN" if block.speaker == "UNKNOWN" else (block.speaker_name or block.speaker)
        if block.speaker != "UNKNOWN" and block.speaker_name:
            label += f" ({block.speaker})"
        if block.uncertain:
            label += " · uncertain"
        if block.start_seconds is not None:
            label += f" · {block.start_seconds:.3f}–{block.end_seconds:.3f} с"
        label += f" · символы {max(chunk.start, block.start)}–{min(chunk.end, block.end)}"
        st.text(label)
    # Streamlit code blocks remove one leading and one trailing newline.
    st.code(f"\n{chunk.text}\n", language=None, wrap_lines=True)


def app():
    start_metrics_server()
    st.set_page_config(page_title="Поиск по документам")
    st.title("Поиск по документам")
    try:
        with observe("store"):
            store = Store(project_path(os.environ.get("RKMMP_RAG_DB") or AI_STORAGE / "rag" / "index.sqlite"))
            docs = store.documents()
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        st.error(f"Хранилище недоступно ({error_type(error)}).")
        return
    by_id = {doc.id: doc for doc in docs}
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
        try:
            if put and upload is not None:
                with observe("import"):
                    document = load_document(upload.name, upload.getvalue(), target)
                    _, outcome = store.put(document, replace_version=by_id[target].version if target else None)
                st.session_state["notice"] = {"added": "Документ добавлен", "updated": "Документ обновлён",
                                              "duplicate": "Этот файл уже индексирован"}[outcome]
                st.rerun()
            if put and upload is None:
                st.info("Выберите файл для индексации.")
            if delete and target is not None:
                with observe("delete"):
                    removed = store.delete(target, by_id[target].version)
                st.session_state["notice"] = "Документ удалён" if removed else "Документ изменён другим запросом."
                st.rerun()
            if delete and target is None:
                st.info("Выберите документ для удаления.")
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
        scope_version = (st.selectbox("Версия", [None, scope_doc.version]) if scope_doc else None)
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
        query = st.text_input("Вопрос", max_chars=2000)
        method = st.selectbox("Метод поиска", ("BM25", "Dense", "Hybrid") if e5_path else ("BM25",))
        top_k = st.slider("Число результатов", 1, 10, 10)
        rebuild = st.checkbox("Переиндексировать E5 перед поиском", disabled=not e5_path)
        label = "DeepSeek" if provider_name == "deepseek" else "локальной моделью"
        ask = st.checkbox(f"Сгенерировать ответ {label}")
        consent = provider_name != "deepseek" or st.checkbox(
            "Разрешаю отправить вопрос и выбранные фрагменты в DeepSeek с учётом настроенного бюджета")
        submitted = st.form_submit_button("Найти")
    snapshot = store.snapshot(docs)
    search_scope = (scope_id, scope_version, scope_meeting, scope_speaker, interval)
    if submitted:
        st.session_state.pop("search_result", None)
        if not query.strip():
            st.info("Введите вопрос.")
        else:
            try:
                with observe_retrieval(method.lower()) as retrieval:
                    chunks, lexical = cached_lexical(docs)
                    filters = SearchFilter(*search_scope)
                    active_filter = any(value is not None for value in search_scope)
                    indices = list(filters.indices(docs, chunks)) if active_filter else None
                    selected = [chunks[i] for i in indices] if active_filter else chunks
                    if active_filter:
                        lexical = BM25(selected)
                    index = lexical
                    if method != "BM25":
                        from src.rag.embeddings import REVISION
                        provider = cached_e5(str(project_path(e5_path)), os.environ.get("RKMMP_RAG_E5_DEVICE", "cpu"), REVISION)
                        dense = store.dense_index(docs, chunks, provider, rebuild=rebuild)
                        if active_filter:
                            dense = Dense(selected, provider, dense.matrix[indices])
                        index = dense if method == "Dense" else Hybrid(lexical, dense)
                    hits = index.search(query, top_k)
                    retrieval.results(len(hits))
                answer = context = generation_error = None
                if ask and hits:
                    if not consent:
                        generation_error = "Подтвердите передачу выбранных фрагментов в DeepSeek."
                    else:
                        try:
                            with observe("generation", backend=provider_name) as generation:
                                if provider_name == "deepseek":
                                    generator = deepseek_generator()
                                elif provider_name == "local":
                                    generator = cached_generator(int(generator_port))
                                else:
                                    raise ValueError("Неизвестный провайдер генерации")
                                answer, context = generator.generate(query, hits)
                                generation.answer(answer.status)
                        except (ImportError, ValueError, OSError, RuntimeError, sqlite3.Error) as error:
                            if isinstance(error, DeepSeekError) and error.code in {"missing_key", "bad_key"}:
                                generation_error = "Проверьте настройку DEEPSEEK_API_KEY."
                            else:
                                generation_error = f"Проверьте параметры генерации ({error_type(error)})."
                st.session_state["search_result"] = (snapshot, search_scope, hits, answer, context, generation_error)
            except (ImportError, ValueError, OSError, RuntimeError, sqlite3.Error) as error:
                st.error(f"Поиск не выполнен ({error_type(error)}).")
    result = st.session_state.get("search_result")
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
