"""Shared document search, grounded generation and source presentation."""
from pathlib import Path
import os
import sqlite3
from threading import RLock

import streamlit as st
from config import project_path
from src.observability import error_type, observe, retrieval_fallback

from src.rag.answers import AnswerGenerator, LlamaServer
from src.rag.deepseek import DeepSeek, DeepSeekBackend, DeepSeekError, MODEL
from src.rag.external_budget import Ledger, Policy
from src.rag.search import SearchFilter
from src.resilience import CircuitOpen, provider_circuit
from src.access import Denied


@st.cache_resource(max_entries=2)
def cached_e5(path, device, revision):
    from src.rag.embeddings import E5
    if Path(path).name != revision:
        raise ValueError("Несовместимая ревизия E5")
    return E5(path, device)


MAX_QUESTION_LENGTH = 2000


@st.cache_resource(max_entries=2)
def local_slot(port):
    # Only the lock is shared. Authorization and workspace snapshots are request-specific.
    return RLock()


@st.cache_resource(max_entries=2)
def cached_circuit(backend):
    return provider_circuit(backend)


def deepseek_generator(owner, *, authorize=None):
    DeepSeek.require_key()
    policy_path = os.environ.get("RKMMP_DEEPSEEK_POLICY")
    ledger_path = os.environ.get("RKMMP_DEEPSEEK_LEDGER")
    if not policy_path or not ledger_path:
        raise ValueError("Укажите файл согласованных лимитов и путь общего журнала DeepSeek")
    policy = Policy.from_file(project_path(policy_path))
    client = DeepSeek(Ledger(project_path(ledger_path), policy), os.environ.get("RKMMP_RAG_MODEL", MODEL),
                      connect_timeout=float(os.getenv("RKMMP_LLM_CONNECT_TIMEOUT","10")),
                      timeout=float(os.getenv("RKMMP_LLM_READ_TIMEOUT","60")),
                      deadline=float(os.getenv("RKMMP_LLM_DEADLINE","75")))
    return AnswerGenerator(DeepSeekBackend(client, "streamlit-grounded-v1:" + owner, authorize=authorize), client.max_output)


def display_source(chunk, source_id=None, *, compact=False):
    if source_id is None:
        st.subheader(f"Фрагмент {chunk.id[:10]}", anchor=f"source-{chunk.id}")
    st.text(f"{chunk.name} · символы {chunk.start}–{chunk.end}")
    details = f"Document ID: {chunk.document_id}\nВерсия: {chunk.version}\nChunk ID: {chunk.id}"
    if compact:
        with st.expander("Сведения об источнике"):
            st.text(details)
    else:
        st.text(details)
    for block in chunk.blocks:
        if block.speaker is None:
            continue
        label = "UNKNOWN" if block.speaker == "UNKNOWN" else (block.speaker_name or block.speaker)
        if compact and block.speaker == "UNKNOWN":
            label = "Не определён"
        if not compact and block.speaker != "UNKNOWN" and block.speaker_name:
            label += f" ({block.speaker})"
        if block.uncertain:
            label += " · Неуверенно" if compact else " · uncertain"
        if block.start_seconds is not None:
            label += f" · {block.start_seconds:.3f}–{block.end_seconds:.3f} с"
        label += f" · символы {max(chunk.start, block.start)}–{min(chunk.end, block.end)}"
        st.text(label)
    # Streamlit code blocks remove one leading and one trailing newline.
    st.code(f"\n{chunk.text}\n", language=None, wrap_lines=True)


def search(store, query, method, top_k, search_scope, rebuild, e5_path, ask,
           provider_name, generator_port, consent, *, external=deepseek_generator, scoped=False, retrieved=None,
           expected_snapshot=None):
    if not query.strip() or len(query) > MAX_QUESTION_LENGTH:
        raise ValueError(f"Вопрос должен содержать от 1 до {MAX_QUESTION_LENGTH} символов.")
    access = store.access
    try:
        provider = None
        if method != "BM25":
            from src.rag.embeddings import REVISION
            provider = cached_e5(str(project_path(e5_path)), os.environ.get("RKMMP_RAG_E5_DEVICE", "cpu"), REVISION)
        snapshot, hits = store.search(query, method, top_k, SearchFilter(*search_scope),
                                      provider, rebuild, scoped=scoped)
    except Denied:
        raise
    except (ImportError,OSError,RuntimeError,ValueError):
        if method == "BM25":
            raise
        st.warning("Векторный поиск недоступен. Показаны результаты BM25.")
        retrieval_fallback(method.lower())
        method = "BM25"
        snapshot, hits = store.search(query, "BM25", top_k, SearchFilter(*search_scope), scoped=scoped)
    if expected_snapshot is not None and snapshot != expected_snapshot:
        raise Denied()
    if retrieved is not None:
        retrieved(method, bool(hits))
    answer = context = generation_error = None
    if ask and hits:
        if not consent:
            generation_error = "Подтвердите передачу выбранных фрагментов в DeepSeek."
        else:
            try:
                store.verify(snapshot)
                with observe("generation", backend=provider_name) as generation:
                    if provider_name == "deepseek":
                        generator = external(access.principal().id, authorize=lambda: store.verify(snapshot))
                        answer, context = cached_circuit("deepseek").run(
                            lambda: generator.generate(query, hits),
                            cached=lambda result: result[1].completion is None
                            or bool(result[1].completion.get("cache_hit")))
                    elif provider_name == "local":
                        port = int(generator_port)
                        with local_slot(port):
                            backend = LlamaServer(port, authorize=lambda: store.verify(snapshot))
                            answer, context = AnswerGenerator(backend).generate(query, hits)
                    else:
                        raise ValueError("Неизвестный провайдер генерации")
                    generation.answer(answer.status)
            except Denied:
                raise
            except (ImportError, ValueError, OSError, RuntimeError, sqlite3.Error) as error:
                retrieval_fallback(provider_name)
                if isinstance(error,CircuitOpen):
                    generation_error = "Генерация временно приостановлена. Источники доступны."
                elif isinstance(error, DeepSeekError) and error.code in {"missing_key", "bad_key"}:
                    generation_error = ("Проверьте настройку DEEPSEEK_API_KEY." if external is deepseek_generator
                                        else "Проверьте файл ключа DeepSeek.")
                else:
                    generation_error = f"Проверьте параметры генерации ({error_type(error)})."
    store.verify(snapshot)
    return snapshot, hits, answer, context, generation_error
