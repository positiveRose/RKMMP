"""Fresh-process memory observations and a real E5 Streamlit AppTest."""
import argparse
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
from statistics import median

import numpy as np

from rag_study.comparison import MODEL, timed
from rag_study.run import read_chunks, save
from src.rag.embeddings import E5


class MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
        (field, ctypes.c_size_t) for field in ("PeakWorkingSetSize", "WorkingSetSize",
            "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
            "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")
    ]


def working_set():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = (
        wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
    kernel.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.WorkingSetSize


def profile(root, device, suffix):
    initial_rss = working_set()
    model, load_ms = timed(lambda: E5(MODEL, device), device)
    loaded_rss = working_set()
    chunks = list(read_chunks(root / "C1/chunks.json").values())
    texts = [c.text for c in chunks]
    model.encode(texts[:16], "passage")
    durations = []
    rss = []
    for _ in range(3):
        vectors, elapsed = timed(lambda: model.encode(texts, "passage"), device)
        assert np.isfinite(vectors).all()
        durations.append(elapsed)
        rss.append(working_set())
    save(root / f"process_{device}_{suffix}.json",
         dict(device=device, initial_rss=initial_rss, loaded_rss=loaded_rss,
              after_index_rss=rss, load_ms=load_ms, indexing_ms=durations,
              median_index_ms=median(durations), batch_size=model.batch_size))


def app_test(root):
    from time import time
    from unittest.mock import patch
    from src import streamlit_auth
    from src.access import Accounts, Access, Identity, private_root
    from src.workspaces import RagWorkspace

    private = private_root(root.resolve() / "streamlit_e5_private")
    private.mkdir(mode=0o700, exist_ok=False)
    issuer = "https://issuer.example.invalid"
    registry = Accounts(private, initialize=True)
    registry.bootstrap(issuer, "fixture")
    now = time()
    identity = Identity.from_claims(dict(iss=issuer, sub="fixture", iat=now - 1, exp=now + 600), issuer)
    store = RagWorkspace(Access(registry, identity))
    settings = dict(RKMMP_AUTH_MODE="oidc", RKMMP_AUTH_ROOT=str(private),
                    RKMMP_OIDC_ISSUER=issuer, RKMMP_RAG_E5=str(MODEL),
                    RKMMP_RAG_E5_DEVICE="cpu", RKMMP_RAG_PROVIDER="local",
                    RKMMP_RAG_LLM_PORT="65534")
    with patch.dict(os.environ, settings), patch.object(streamlit_auth, "oidc_configured", return_value=True), \
            patch.object(streamlit_auth, "session_identity", return_value=identity):
        _exercise_app(root, store)


def _exercise_app(root, store):
    from io import BytesIO
    import json
    from docx import Document
    from streamlit.testing.v1 import AppTest
    from src.rag.search import ChunkConfig, split_document

    path = store.store.path
    ui = AppTest.from_file(str(Path("rag_app.py").resolve()), default_timeout=45).run()
    assert not ui.exception
    by_label = lambda widgets, label: next(widget for widget in widgets if widget.label == label)

    def upload(name, raw):
        ui.file_uploader[0].clear().upload(name, raw, "application/octet-stream")
        by_label(ui.button, "Индексировать").click().run()
        assert not ui.exception and not ui.error

    original = "Сессия Redis v2.14 живёт пять минут.\r\nСлужебное примечание.\n"
    upload("plan.txt", original.encode())
    word = Document()
    word.add_paragraph("Сессия Redis v2.14 живёт тридцать минут.")
    buffer = BytesIO()
    word.save(buffer)
    upload("spec.docx", buffer.getvalue())
    spoken = "Сессия Redis живёт семь минут."
    speech = dict(source="call.wav", duration=8, language="ru", processed_at="2026-12-07",
                  speakers={"SPEAKER_00": "Участник А"},
                  segments=[dict(start=1, end=2, text=spoken, speaker="SPEAKER_00", uncertain=True),
                            dict(start=4, end=5, text="Пока неизвестно", speaker=None)])
    upload("call.json", json.dumps(speech, ensure_ascii=False).encode())
    docs = {doc.name: doc for doc in store.documents()}
    assert set(docs) == {"plan.txt", "spec.docx", "call.json"}
    assert docs["plan.txt"].text == original
    assert docs["spec.docx"].text == "Сессия Redis v2.14 живёт тридцать минут."
    call = docs["call.json"]
    chunk, = split_document(call, ChunkConfig("C1", 64, 12))
    by_label(ui.selectbox, "Документ").set_value(call.id).run()
    by_label(ui.selectbox, "ID говорящего").set_value("SPEAKER_00").run()
    by_label(ui.checkbox, "Ограничить время реплик").check().run()
    by_label(ui.number_input, "Конец, с").set_value(3).run()
    by_label(ui.slider, "Число результатов").set_value(1)
    results = {}
    for method in ("BM25", "Dense", "Hybrid"):
        by_label(ui.selectbox, "Метод поиска").set_value(method)
        ui.text_input[0].set_value("Сессия Redis")
        by_label(ui.button, "Найти").click().run()
        assert not ui.exception and not ui.error, [item.value for item in ui.error]
        sources = [item for item in ui.expander if item.label.startswith("1. ")]
        assert len(sources) == 1
        texts = [item.value for item in sources[0].text]
        assert any(item.value == chunk.text for item in sources[0].code)
        assert any(all(x in value for x in (call.id, call.version, chunk.id)) for value in texts)
        assert any("Участник А (SPEAKER_00)" in value and "uncertain" in value and "1.000–2.000 с" in value
                   for value in texts)
        assert any("UNKNOWN" in value and "4.000–5.000 с" in value for value in texts)
        results[method] = dict(text=chunk.text, document_id=call.id, version=call.version, chunk_id=chunk.id)
        ui.run()
        assert not ui.exception and any(chunk.text == item.value for item in ui.code)
    by_label(ui.number_input, "Начало, с").set_value(2).run()
    by_label(ui.button, "Найти").click().run()
    assert any("Фрагменты не найдены" in item.value for item in ui.info)
    by_label(ui.number_input, "Начало, с").set_value(0).run()
    by_label(ui.checkbox, "Переиндексировать E5 перед поиском").check()
    by_label(ui.button, "Найти").click().run()
    assert not ui.exception and not ui.error
    assert any(chunk.text == item.value for item in ui.code)

    by_label(ui.selectbox, "Документ").set_value(None).run()
    by_label(ui.checkbox, "Ограничить время реплик").uncheck().run()
    by_label(ui.slider, "Число результатов").set_value(3)
    by_label(ui.button, "Найти").click().run()
    found = [item for item in ui.expander if item.label[:1] in ("1", "2", "3")]
    assert len(found) == 3
    visible = [t.value for item in found for t in item.code]
    assert original in visible
    assert docs["spec.docx"].text in visible
    assert chunk.text in visible
    assert not by_label(ui.checkbox, "Сгенерировать ответ локальной моделью").value

    replaced = "Сессия Redis v2.15 живёт десять минут."
    by_label(ui.selectbox, "Документ для обновления или удаления").set_value(docs["plan.txt"].id)
    upload("plan-new.txt", replaced.encode())
    latest = next(d for d in store.documents() if d.id == docs["plan.txt"].id)
    assert latest.version != docs["plan.txt"].version
    assert not any(item.value == original for item in ui.code)
    by_label(ui.button, "Найти").click().run()
    assert any(item.value == replaced for item in ui.code)
    assert not any(item.value == original for item in ui.code)

    by_label(ui.selectbox, "Документ для обновления или удаления").set_value(latest.id)
    by_label(ui.button, "Удалить выбранный документ").click().run()
    by_label(ui.button, "Найти").click().run()
    assert all(doc.id != latest.id for doc in store.documents())
    assert not any(item.value in (original, replaced) for item in ui.code)
    save(root / "streamlit_e5.json", dict(methods=results, rerun=True, prefilter_document=True,
        prefilter_speaker=True, half_open_time=True, reindex=True, documents=["TXT", "DOCX", "Dialogue JSON"],
        original_preserved=True, conflicting_documents_visible=True, stale_after_update_or_delete=False,
        generation_requested=False, browser=False, index=str(path)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("mode", choices=("cpu", "cuda", "streamlit"))
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "streamlit":
        app_test(args.experiment)
    else:
        profile(args.experiment, args.mode, args.repeat)
