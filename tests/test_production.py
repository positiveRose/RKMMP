from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from decimal import Decimal
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sqlite3
import subprocess
from threading import Event, Thread
from urllib.request import ProxyHandler, build_opener

import numpy as np
import pytest

from config import Settings
from src import observability as telemetry
from src.models import Dialogue
from src.rag.answers import AnswerGenerator, InvalidAnswer
from src.rag.deepseek import DeepSeek, DeepSeekBackend
from src.rag.documents import load_document
from src.rag.external_budget import Ledger, Policy
from src.rag.search import ChunkConfig, Hit, split_document
from src.rag.store import Store


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(telemetry, "_registry", telemetry.Registry())
    monkeypatch.setenv("RKMMP_METRICS", "1")
    monkeypatch.delenv("RKMMP_LOG_DIR", raising=False)
    return telemetry._registry


def test_parallel_metrics_and_timeout_without_double_count(registry):
    def lookup(i):
        with telemetry.observe_retrieval("bm25") as measured:
            measured.results(i % 2)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lookup, range(80)))
    with pytest.raises(TimeoutError), telemetry.observe("generation", backend="local"):
        raise TimeoutError("private diagnostic detail")
    data = registry.render()
    assert 'rkmmp_operations_total{operation="retrieval",status="success"} 80' in data
    assert 'rkmmp_empty_results_total{backend="bm25"} 40' in data
    assert 'rkmmp_operations_in_progress{operation="retrieval"} 0' in data
    assert 'rkmmp_operations_in_progress{operation="generation"} 0' in data
    assert 'rkmmp_timeouts_total{operation="generation"} 1' in data
    assert 'rkmmp_retrieval_duration_seconds_bucket{backend="bm25",status="success",le="+Inf"} 80' in data
    assert "private diagnostic detail" not in data


def test_disabled_and_unknown_labels(registry, monkeypatch):
    with telemetry.observe_retrieval("private user query") as measured:
        measured.results(1)
    assert not registry.series
    monkeypatch.setenv("RKMMP_METRICS", "0")
    with telemetry.observe_retrieval("bm25") as measured:
        measured.results(0)
    telemetry.llm_attempt("deepseek", None, (10, 5))
    assert not registry.series


def test_logging_has_correlation_without_messages_or_duplicate_handlers(registry, monkeypatch, tmp_path):
    logs = tmp_path / "private"
    marker = "synthetic restricted diagnostic"
    monkeypatch.setenv("RKMMP_LOG_DIR", str(logs))
    with telemetry.observe("audio"):
        with pytest.raises(ValueError), telemetry.observe("audio", stage="prepare", device="cpu"):
            raise ValueError(marker)
    with telemetry.observe("store"):
        pass
    telemetry._log_queue.join()
    path, = logs.glob("*.jsonl")
    content = path.read_text(encoding="utf-8")
    entries = [json.loads(row) for row in content.splitlines()]
    assert len(entries) == 3 and marker not in content and str(logs) not in content
    assert entries[0]["correlation_id"] == entries[1]["correlation_id"] != entries[2]["correlation_id"]
    assert entries[0]["error_type"] == "validation"
    assert len(telemetry._log.handlers) == 1
    assert "correlation_id" not in registry.render()
    for handler in telemetry._log.handlers[:]:
        telemetry._log.removeHandler(handler)
        handler.close()


def test_log_rotation_and_unavailable_destination_does_not_break_operation(registry, monkeypatch, tmp_path):
    monkeypatch.setenv("RKMMP_LOG_DIR", str(tmp_path / "logs"))
    with telemetry.observe("store"):
        pass
    try:
        telemetry._log_queue.join()
        handler, = telemetry._log.handlers
        handler.maxBytes = 250
        for _ in range(8):
            with telemetry.observe("store"):
                pass
        telemetry._log_queue.join()
        assert list((tmp_path / "logs").glob("*.jsonl.1"))
        assert len(list((tmp_path / "logs").glob("*.jsonl.*"))) <= 3
        target = tmp_path / "regular-file"
        target.touch()
        monkeypatch.setenv("RKMMP_LOG_DIR", str(target))
        with telemetry.observe("store"):
            assert True
        telemetry._log_queue.join()
        assert registry.series["operations_total", ("store", "success")] == 10
        assert registry.series["log_write_failures_total", ()] == 1
        assert ("log_events_dropped_total", ()) not in registry.series
    finally:
        for active in telemetry._log.handlers[:]:
            telemetry._log.removeHandler(active)
            active.close()


def test_log_queue_backpressure_drops_events_without_blocking(registry, monkeypatch, tmp_path):
    from queue import Full

    def full(_):
        raise Full

    monkeypatch.setenv("RKMMP_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(telemetry._log_queue, "put_nowait", full)
    with telemetry.observe("store"):
        pass
    assert registry.series["operations_total", ("store", "success")] == 1
    assert registry.series["log_events_dropped_total", ()] == 1


def test_one_loopback_metrics_service(registry, monkeypatch):
    monkeypatch.setattr(telemetry, "_server", None)
    monkeypatch.setattr(telemetry, "_server_port", None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("RKMMP_METRICS_PORT", str(port))
    with ThreadPoolExecutor(max_workers=4) as pool:
        addresses = list(pool.map(lambda _: telemetry.start_metrics_server(), range(8)))
    server = telemetry._server
    try:
        assert addresses == [("127.0.0.1", port)] * 8
        with telemetry.observe("store"):
            pass
        with build_opener(ProxyHandler({})).open(f"http://127.0.0.1:{port}/metrics", timeout=2) as reply:
            assert reply.headers["Content-Type"].startswith("text/plain")
            assert b'rkmmp_operations_total{operation="store",status="success"} 1' in reply.read()
    finally:
        server.shutdown()
        server.server_close()


@contextmanager
def mock_http(mode):
    calls = []
    release = Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            calls.append(1)
            if mode == "disconnect":
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            if mode == "slow":
                release.wait(.25)
            response = 200 if not isinstance(mode, int) else mode
            claim = {"text": "Test claim", "source_ids": ["S99" if mode == "invalid_source" else "S1"]}
            body = json.dumps({"status": "answered", "claims": [claim], "missing": []})
            if mode == "schema":
                body = json.dumps({"status": "other", "claims": [], "missing": []})
            if mode == "empty":
                body = ""
            if mode == "json":
                body = "{broken"
            payload = json.dumps({"usage": {"prompt_tokens": 40, "completion_tokens": 5},
                                  "choices": [{"finish_reason": "stop", "message": {"content": body}}]}).encode()
            with suppress(OSError):
                self.send_response(response)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .025}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/mock", calls
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize(("mode","count","outcome","pending"), [
    (400,1,"rejected",False), (401,1,"rejected",False), (403,1,"rejected",False),
    (429,2,"rate_limit",False), (500,1,"provider",True), (502,1,"provider",True),
    (503,1,"provider",True), ("slow",1,"timeout",True), ("disconnect",1,"network",True),
    ("json",2,"invalid_response",False), ("schema",2,"invalid_response",False),
    ("empty",2,"invalid_response",False), ("invalid_source",2,"invalid_response",False),
    ("success",1,None,False),
])
def test_local_mock_http_failures(mode, count, outcome, pending, registry, monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic mock credential".replace(" ", "-"))
    monkeypatch.setattr("src.rag.deepseek.sleep", lambda _: None)
    ledger = Ledger(tmp_path / "mock.sqlite", Policy(6, Decimal("1"), Decimal("1"), Decimal("1")))
    with mock_http(mode) as (url, calls):
        monkeypatch.setattr("src.rag.deepseek.URL", url)
        client = DeepSeek(ledger, timeout=.08 if mode == "slow" else 3)
        doc = load_document("example.txt", b"Test claim")
        hits = [Hit(split_document(doc, ChunkConfig())[0], 1)]
        generator = AnswerGenerator(DeepSeekBackend(client, "local-test"), client.max_output)
        if outcome:
            with pytest.raises(InvalidAnswer):
                generator.generate("Which claim?", hits)
        else:
            assert generator.generate("Which claim?", hits)[0].status == "answered"
            assert generator.generate("Which claim?", hits)[0].status == "answered"
        assert len(calls) == count
    assert bool(ledger.pending()) is pending
    status = "error" if outcome else "success"
    assert registry.series["llm_requests_total", ("deepseek", status)] == count
    if outcome:
        assert registry.series["llm_failures_total", ("deepseek", outcome)] == count
    else:
        assert registry.series["llm_input_tokens_total", ("deepseek",)] == 40
        assert registry.series["llm_output_tokens_total", ("deepseek",)] == 5


def test_corrupt_worker_result_falls_back_without_raw_worker_data(registry, tmp_path, monkeypatch):
    from src.pipeline import run_stage
    seen = []
    def simulated(command, **_):
        seen.append(command[-1])
        Path(command[-2]).write_text("{broken" if command[-1] == "cuda" else '{"device":"cpu"}')
        return subprocess.CompletedProcess(command, 0, b"", b"synthetic restricted diagnostic")
    monkeypatch.setattr("src.pipeline.subprocess.run", simulated)
    warnings = []
    assert run_stage("transcription", "fixture.wav", Settings(), tmp_path, warnings) == {"device":"cpu"}
    assert seen == ["cuda", "cpu"]
    assert "synthetic restricted diagnostic" not in (tmp_path / "transcription_cuda_error.txt").read_text(encoding="utf-8")
    assert registry.series["device_fallback_total", ("transcription",)] == 1


def test_export_failure_leaves_previous_files_and_no_partial_exports(tmp_path, monkeypatch):
    from src.document_export import export_documents
    example = Path(__file__).resolve().parents[1] / "examples" / "meeting.json"
    dialogue = Dialogue.from_dict(json.loads(example.read_text(encoding="utf-8")))
    previous = export_documents(dialogue, tmp_path)
    def full(*_):
        raise OSError(errno.ENOSPC, "simulated storage error")
    monkeypatch.setattr("docx.document.Document.save", full)
    with pytest.raises(OSError) as exc:
        export_documents(dialogue, tmp_path)
    assert exc.value.errno == errno.ENOSPC
    assert all(path.is_file() for path in previous.values())
    assert list(tmp_path.iterdir()) == [previous["txt"].parent]


def test_test_database_lock_rolls_back_and_reopens(tmp_path, monkeypatch):
    store = Store(tmp_path / "test.sqlite")
    first = load_document("first.txt", b"first")
    store.put(first)
    real_connect = sqlite3.connect
    monkeypatch.setattr("src.rag.store.sqlite3.connect", lambda path, timeout: real_connect(path, timeout=.03))
    with real_connect(store.path) as locker:
        locker.execute("BEGIN IMMEDIATE")
        another = load_document("second.txt", b"second")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            store.put(another)
    assert Store(store.path).documents() == (first,)
    assert store.put(another)[1] == "added"
    assert store.put(another)[1] == "duplicate"


def test_reindex_version_conflict_does_not_publish_stale_vectors(tmp_path):
    store = Store(tmp_path / "test.sqlite")
    original = load_document("summary.txt", b"first")
    store.put(original)
    snapshot = store.documents()
    chunks = split_document(original, ChunkConfig())
    begun, release = Event(), Event()

    class Provider:
        model_id, revision, dimension = "fixture", "v1", 2
        def encode(self, texts, role):
            begun.set()
            assert release.wait(5)
            return np.array([[1.0, 0.0]], np.float32)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(store.dense_index, snapshot, chunks, Provider())
        try:
            assert begun.wait(5)
            updated = load_document("summary.txt", b"second", original.id)
            assert store.put(updated, replace_version=original.version)[1] == "updated"
        finally:
            release.set()
        with pytest.raises(ValueError, match="изменились"):
            future.result(timeout=5)
    assert store.documents() == (updated,)
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT COUNT(*) FROM dense").fetchone()[0] == 0



def test_open_current_store_for_reading_while_writer_holds_reservation(tmp_path, monkeypatch):
    store = Store(tmp_path / "readable.sqlite")
    doc = load_document("example.txt", b"existing version")
    store.put(doc)
    real_connect = sqlite3.connect
    monkeypatch.setattr("src.rag.store.sqlite3.connect", lambda path, timeout: real_connect(path, timeout=.03))
    with real_connect(store.path) as locker:
        locker.execute("BEGIN IMMEDIATE")
        assert Store(store.path).documents() == (doc,)


def test_user_sessions_have_separate_document_catalogues(ui_auth, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from src.access import Access
    from src.workspaces import RagWorkspace

    registry, identity, current = ui_auth
    monkeypatch.delenv("RKMMP_RAG_E5", raising=False)
    RagWorkspace(Access(registry, identity("alpha"))).put("alpha.txt", b"alpha marker")
    RagWorkspace(Access(registry, identity("beta"))).put("beta.txt", b"beta marker")
    entry = Path(__file__).resolve().parents[1] / "rag_app.py"
    first = AppTest.from_file(entry).run()
    current["identity"] = identity("beta")
    second = AppTest.from_file(entry).run()
    assert not first.exception and not second.exception
    assert any("alpha.txt" in item.value for item in first.text)
    assert not any("beta.txt" in item.value for item in first.text)
    assert any("beta.txt" in item.value for item in second.text)
    assert not any("alpha.txt" in item.value for item in second.text)


def test_log_replaces_untrusted_correlation_with_opaque_id(registry, monkeypatch, tmp_path):
    monkeypatch.setenv("RKMMP_LOG_DIR", str(tmp_path))
    marker = "synthetic private question"
    with telemetry.correlation(marker) as identifier, telemetry.observe("store"):
        pass
    telemetry._log_queue.join()
    record = json.loads(next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8"))
    assert marker not in json.dumps(record)
    assert record["correlation_id"] == identifier and len(identifier) == 32
    with telemetry.correlation(identifier) as nested:
        assert nested == identifier


def test_standalone_worker_discards_unused_diagnostics(tmp_path, monkeypatch):
    from src.pipeline import WorkerFailure, run_stage

    def simulate(command, **options):
        assert options.get("stdout") == options.get("stderr") == subprocess.DEVNULL
        assert not options.get("capture_output")
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr("src.pipeline.subprocess.run", simulate)
    with pytest.raises(WorkerFailure):
        run_stage("transcription", "fixture.wav", Settings(device="cpu"), tmp_path, [])


def test_log_rotation_failure_is_counted_once(registry, monkeypatch, tmp_path, capsys):
    marker = "SYNTHETIC_ISOLATION_MARKER"
    monkeypatch.setenv("RKMMP_LOG_DIR", str(tmp_path))
    handler = telemetry._handler(str(tmp_path))

    def error(*args):
        raise OSError(marker)

    with monkeypatch.context() as patch:
        patch.setattr(handler, "shouldRollover", error)
        with telemetry.observe("store"):
            pass
        telemetry._log_queue.join()
    assert registry.series["log_write_failures_total", ()] == 1
    with telemetry.observe("store"):
        pass
    telemetry._log_queue.join()
    assert marker not in registry.render() + str(capsys.readouterr())
    assert marker not in next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8")


def test_worker_environment_does_not_include_unrelated_credentials(tmp_path, monkeypatch):
    from src.pipeline import WorkerFailure, run_stage

    marker = "SYNTHETIC_ISOLATION_MARKER"
    monkeypatch.setenv("DEEPSEEK_API_KEY", marker)
    monkeypatch.setenv("GITHUB_TOKEN", marker)
    monkeypatch.setenv("HF_TOKEN", marker)
    monkeypatch.setenv("RKMMP_DEEPSEEK_LEDGER", marker)

    def simulate(command, **kwargs):
        assert marker not in str(kwargs["env"])
        return subprocess.CompletedProcess(command, 1)

    with pytest.raises(WorkerFailure):
        run_stage("transcription", "fixture.wav", Settings(device="cpu"), tmp_path, [], runner=simulate)


def test_shutdown_waits_for_inflight_log(registry, monkeypatch, tmp_path, request):
    monkeypatch.setenv("RKMMP_LOG_DIR", str(tmp_path))
    # Do not replace a queue while an earlier test's consumer is still alive.
    telemetry._stop_logging()
    assert telemetry._log_thread is None or not telemetry._log_thread.is_alive()
    telemetry._log_thread = None
    telemetry._log_stop.clear()
    def restart():
        telemetry._stop_logging()
        telemetry._log_thread = None
        telemetry._log_stop.clear()
    request.addfinalizer(restart)
    entered, finish = Event(), Event()

    def operation():
        with telemetry.observe("store"):
            entered.set()
            assert finish.wait(5)

    with ThreadPoolExecutor(2) as pool:
        active = pool.submit(operation)
        assert entered.wait(5)
        stopping = pool.submit(telemetry._stop_logging)
        assert not telemetry._log_stop.wait(.1)
        finish.set()
        active.result(timeout=5)
        stopping.result(timeout=5)
    assert not telemetry._log_thread.is_alive()
    assert len(next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8").splitlines()) == 1
    assert ("log_write_failures_total", ()) not in registry.series
