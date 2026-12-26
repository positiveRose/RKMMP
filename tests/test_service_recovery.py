from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Event
from time import perf_counter
from urllib.request import ProxyHandler, build_opener

import pytest

from config import Settings
from src.access import Access, Denied
from src.audio_checkpoint import Execution
from src.audio_jobs import AudioQueue
from src.backup import backup, restore, verify
from src.health import queue_metrics, readiness
from src.rag.deepseek import DeepSeekError
from src.resilience import Circuit, CircuitOpen
from src.workspaces import RagWorkspace


def test_circuit_one_probe_with_controlled_clock():
    clock=[100.]
    breaker=Circuit("deepseek",threshold=5,cooldown=30,clock=lambda:clock[0])
    def failed():
        raise DeepSeekError("http_503","fixture")
    def rejected():
        raise DeepSeekError("http_400","fixture")
    for _ in range(8):
        with pytest.raises(DeepSeekError):
            breaker.run(rejected)
    for _ in range(5):
        with pytest.raises(DeepSeekError):
            breaker.run(failed)
    with pytest.raises(CircuitOpen):
        breaker.run(lambda:pytest.fail("called provider while open"))
    clock[0]+=31
    entered=Event()
    release=Event()
    def probe():
        entered.set()
        assert release.wait(5)
        return "healthy"
    with ThreadPoolExecutor(4) as pool:
        future=pool.submit(breaker.run,probe)
        assert entered.wait(5)
        for _ in range(6):
            with pytest.raises(CircuitOpen):
                breaker.run(lambda:pytest.fail("started an additional probe"))
        release.set()
        assert future.result()=="healthy"
    assert breaker.run(lambda:1)==1


def test_backup_recovers_owner_docs_versions_pending_jobs_and_checkpoint(ui_auth,tmp_path):
    accounts,identity,_=ui_auth
    alpha=identity("alpha")
    beta=identity("beta")
    q=AudioQueue(accounts)
    q.initialize()
    rag=RagWorkspace(Access(accounts,alpha))
    doc,_=rag.put("one.txt",b"old content")
    current,_=rag.put("new.txt",b"new content",doc.id,doc.version)
    key=q.submit(alpha,"sample.wav",b"synthetic",Settings())
    claim=q.claim("worker")
    stage=Execution(q,claim,Event())
    stage.stage("diarization",lambda:{"fixture":True})
    with pytest.raises(ValueError,match="Stop"):
        backup(accounts.root,tmp_path/"rejected-active")
    q.fail(claim,"worker",transient=True)

    backup_root=tmp_path/"backup"
    restored_root=tmp_path/"restored"
    manifest=backup(accounts.root,backup_root)
    assert restore(backup_root,restored_root)==manifest
    restored=AudioQueue(type(accounts)(restored_root))
    assert restored.get(alpha,key).status=="retry_wait"
    with pytest.raises(Denied):
        restored.get(beta,key)
    assert RagWorkspace(Access(restored.accounts,alpha)).versions(doc.id)==(current,doc)
    assert not RagWorkspace(Access(restored.accounts,beta)).documents()
    with pytest.raises(ValueError):
        restore(backup_root,restored_root)
    paths=list(backup_root.glob("users/*/jobs/*/source.wav"))
    (bad,)=paths
    bad.write_bytes(b"damaged")
    with pytest.raises(ValueError,match="checksum"):
        verify(backup_root)


def test_restored_exports_and_search_stay_owner_scoped(ui_auth, tmp_path):
    from src.document_export import export_documents
    from src.job_worker import Worker
    from src.models import AlignedSegment, Dialogue
    from src.rag.search import SearchFilter
    from src.workspaces import AudioWorkspace

    accounts, identity, _ = ui_auth
    owner = identity("alpha")
    queue = AudioQueue(accounts)
    queue.initialize()
    job = queue.submit(owner, "meeting.wav", b"fixture", Settings(device="cpu"))
    dialogue = Dialogue("meeting.wav", "ru", 2, "test", {"S0": "S0"},
                        [AlignedSegment(0, 1, "S0", "Синтетический проект")])

    def processor(*args, execution, output_dir, **kwargs):
        execution.export(lambda: export_documents(dialogue, output_dir))

    assert Worker(queue, processor=processor).run_one()
    audio = AudioWorkspace(Access(accounts, owner))
    payload = audio.read(job, "json")
    rag = RagWorkspace(Access(accounts, owner))
    doc, _ = rag.put("meeting.json", payload)
    backup(accounts.root, tmp_path / "snapshot")
    restore(tmp_path / "snapshot", tmp_path / "restored")
    restored = type(accounts)(tmp_path / "restored")
    access = Access(restored, owner)
    assert access.principal().role == "USER"
    assert AudioWorkspace(access).read(job, "json") == payload
    search = RagWorkspace(access)
    snapshot, hits = search.search("проект", "BM25", 5, SearchFilter())
    assert [hit.chunk.document_id for hit in hits] == [doc.id]
    for who in ("operator", "beta"):
        foreign = Access(restored, identity(who))
        with pytest.raises(Denied):
            AudioWorkspace(foreign).read(job, "json")
        assert not RagWorkspace(foreign).documents()
    search.delete(doc.id, doc.version)
    with pytest.raises(Denied):
        search.verify(snapshot)
    assert not search.search("проект", "BM25", 5, SearchFilter())[1]


def test_durable_queue_scrape_and_readiness(ui_auth,monkeypatch):
    from src import observability
    from socket import socket
    accounts,identity,_=ui_auth
    queue=AudioQueue(accounts)
    queue.initialize()
    queue.submit(identity("alpha"),"synthetic.wav",b"fixture",Settings())
    queue.beat("one")
    assert readiness("worker",queue)["status"]=="healthy"
    assert readiness("worker",AudioQueue(accounts,clock=lambda:queue.clock()+31))["status"]=="unavailable"
    monkeypatch.setattr(observability,"_server",None)
    monkeypatch.setattr(observability,"_server_port",None)
    monkeypatch.delenv("RKMMP_METRICS_INTERNAL",raising=False)
    with socket() as listener:
        listener.bind(("127.0.0.1",0))
        port=listener.getsockname()[1]
    monkeypatch.setenv("RKMMP_METRICS_PORT",str(port))
    monkeypatch.setenv("RKMMP_METRICS","1")
    try:
        assert observability.start_metrics_server(metrics=lambda:queue_metrics(queue),
                                                   health=lambda:readiness("worker",queue))==("127.0.0.1",port)
        client=build_opener(ProxyHandler({}))
        with client.open(f"http://127.0.0.1:{port}/metrics",timeout=3) as response:
            metrics=response.read().decode()
        with client.open(f"http://127.0.0.1:{port}/ready",timeout=3) as response:
            assert b'"healthy"' in response.read()
        assert 'rkmmp_queue_jobs{status="queued"} 1' in metrics
        assert 'rkmmp_queue_events_total{status="enqueued"} 1' in metrics
        assert "synthetic.wav" not in metrics and "alpha" not in metrics
    finally:
        if observability._server:
            observability._server.shutdown()
            observability._server.server_close()


def test_vector_unavailability_keeps_bm25_results_with_visible_status(ui_access,monkeypatch):
    from streamlit.testing.v1 import AppTest
    from src.rag.embeddings import REVISION
    scope=RagWorkspace(ui_access)
    scope.put("demo.txt",b"calibration fixture")
    monkeypatch.setenv("RKMMP_RAG_E5","model-does-not-exist/"+REVISION)
    monkeypatch.setenv("RKMMP_RAG_PROVIDER","local")
    ui=AppTest.from_file(Path(__file__).resolve().parents[1]/"rag_app.py").run()
    ui.text_input[0].set_value("calibration")
    next(option for option in ui.selectbox if option.label=="Метод поиска").set_value("Dense")
    next(button for button in ui.button if button.label=="Найти").click().run()
    assert not ui.exception
    assert any("BM25" in item.value for item in ui.warning)
    assert any("calibration fixture" in item.value for item in ui.code)


def test_provider_body_deadline_uses_controlled_monotonic_time(monkeypatch):
    from src.rag.deepseek import DeepSeek
    clock=iter((1.,4.))
    monkeypatch.setattr("src.rag.deepseek.monotonic",lambda:next(clock))
    class Slow:
        def read(self,limit):
            return b"x"
    with pytest.raises(TimeoutError):
        DeepSeek(None,deadline=3)._body(Slow(),3.)


def test_future_heartbeat_cannot_hide_live_worker(ui_auth, monkeypatch):
    accounts, _, _ = ui_auth
    clock = [1000]
    queue = AudioQueue(accounts, clock=lambda: clock[0])
    queue.initialize()
    monkeypatch.setattr(queue, "disk_free", lambda: 10**12)
    queue.beat("future")
    clock[0] = 900
    assert readiness("worker", queue)["status"] == "unavailable"
    queue.beat("current")
    assert readiness("worker", queue)["status"] == "healthy"
    assert "rkmmp_worker_available 1" in queue_metrics(queue)


def test_backup_checks_job_source_against_queue(ui_auth, tmp_path, monkeypatch):
    accounts, identity, _ = ui_auth
    queue = AudioQueue(accounts)
    queue.initialize()
    monkeypatch.setattr(queue, "disk_free", lambda: 10**12)
    queue.submit(identity("alpha"), "fixture.wav", b"synthetic", Settings())
    next(accounts.root.glob("users/*/jobs/*/source.wav")).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        backup(accounts.root, tmp_path / "backup")


@pytest.mark.parametrize("folder_name", [".legacy", "rkmm_stage1_meeting"])
def test_backup_includes_legacy_dot_export(ui_auth, tmp_path, folder_name):
    accounts, identity, _ = ui_auth
    home = Access(accounts, identity("alpha")).directory()
    folder = home / "results" / folder_name
    folder.mkdir(parents=True)
    (folder / "transcript.txt").write_bytes(b"fixture")
    manifest = backup(accounts.root, tmp_path / "backup")
    assert any(path.endswith(f"/{folder_name}/transcript.txt") for path in manifest["files"])
