from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Event
from time import sleep

import pytest

from config import Settings
from src.access import Denied
from src.audio_checkpoint import Execution, checksum, process_lock
from src.audio_jobs import AudioQueue, JobRejected, LeaseLost, Limits
from src.document_export import export_documents
from src.job_worker import Worker
from src.models import AlignedSegment, Dialogue
from src.workspaces import AudioWorkspace


@pytest.fixture
def queue(ui_auth, monkeypatch):
    accounts, identity, _ = ui_auth
    clock = [1000.]
    service = AudioQueue(accounts, Limits(lease=3,deadline=60,stage_timeout=30), lambda:clock[0])
    from src.storage_space import Requirement, DEFAULT_RESERVE
    monkeypatch.setattr("src.audio_jobs.temporary_storage", lambda: Requirement(accounts.root, DEFAULT_RESERVE))
    service.initialize()
    service.initialize()
    return service,identity,clock


def input_job(queue,identity,data=b"synthetic"):
    return queue.submit(identity,"sample.wav",data,Settings(device="cpu"))


def transcript():
    return Dialogue("sample.wav","ru",2,"test",{"S0":"S0"},[AlignedSegment(0,1,"S0","синтетика")])


def test_queue_accepts_long_unicode_filename_with_supported_extension(queue):
    q, identity, _ = queue
    user = identity("alpha")
    key = q.submit(user, "Запись тестового совещания! " * 12 + ".wav", b"fixture", Settings())
    job = q.get(user, key)
    assert len(job.source_name) == 240
    assert job.source_name.endswith(".wav")
    assert job.suffix == ".wav"


def test_atomic_claim_each_job_once_and_owner_scope(queue):
    q,identity,_=queue
    first=input_job(q,identity("alpha"))
    assert first==input_job(q,identity("alpha"))
    assert first!=input_job(q,identity("beta"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        selected=[job for job in pool.map(q.claim,map(str,range(8))) if job]
    assert len(selected)==1 and selected[0].id==first
    with pytest.raises(Denied):
        q.get(identity("beta"),first)
    with pytest.raises(Denied):
        q.cancel(identity("operator"),first)


def test_atomic_admission_and_disk_rejection(queue,monkeypatch):
    q,identity,_=queue
    q.limits=replace(q.limits,pending=2,per_owner=2)
    def submit(i):
        try:
            return input_job(q,identity("alpha"),str(i).encode())
        except JobRejected as error:
            assert error.code=="queue_full"
            return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(item is not None for item in pool.map(submit,range(8)))==2
    q.limits=replace(q.limits,pending=12)
    monkeypatch.setattr(q,"disk_free",lambda:q.limits.reserve_mib*1024**2)
    with pytest.raises(JobRejected,match="disk"):
        input_job(q,identity("beta"))
    assert q.list(identity("beta"))==[]


def test_deadline_and_generation_cannot_finalize_twice(queue):
    q,identity,clock=queue
    key=input_job(q,identity("alpha"))
    old=q.claim("old")
    q.progress(old,"prepare",5)
    clock[0]+=2
    q.renew(old)
    clock[0]+=2
    assert q.claim("new") is None
    clock[0]+=2
    current=q.claim("new")
    assert current.id==key and current.generation==old.generation+1
    with pytest.raises(LeaseLost):
        q.checkpoint(old,"export","test")
    with pytest.raises(LeaseLost):
        q.complete(old,old.generation,"result")
    q.checkpoint(current,"export","test")
    q.complete(current,current.generation,"result")
    with pytest.raises(LeaseLost):
        q.complete(current,current.generation,"result")
    assert q.get(identity("alpha"),key).status=="completed"


def test_revoke_after_submit_and_during_attempt_even_if_reenabled(queue):
    q,identity,_=queue
    user=identity("alpha")
    admin=identity("operator")
    pk=q.accounts.principal(user).id
    key=input_job(q,user)
    job=q.claim("one")
    assert job.id==key
    other=input_job(q,user,b"another")
    q.accounts.update(admin,pk,role="USER",active=False)
    with pytest.raises(LeaseLost):
        q.renew(job)
    with pytest.raises(Denied):
        q.list(user)
    q.accounts.update(admin,pk,role="USER",active=True)
    assert q.claim("two") is None
    assert q.get(user,key).status==q.get(user,other).status=="cancelled"
    from src.health import queue_metrics
    assert 'rkmmp_queue_events_total{status="owner_revoked"} 2' in queue_metrics(q)
    q.accounts.update(admin,pk,role="USER",active=False)
    assert 'rkmmp_queue_events_total{status="owner_revoked"} 2' in queue_metrics(q)


def test_stage_restore_checks_content_and_dependency_chain(queue):
    q,identity,clock=queue
    input_job(q,identity("alpha"))
    first=q.claim("one")
    attempt=Execution(q,first,Event())
    def pcm():
        file=attempt.root/"incoming.wav"
        file.write_bytes(b"synthetic pcm")
        return file,1.0
    attempt.pcm(pcm)
    attempt.stage("diarization",lambda:{"version":1})
    attempt.stage("transcription",lambda:{"version":1})
    (attempt.root/"transcription.json").write_text("wrong")
    clock[0]+=4
    next_job=q.claim("two")
    new=Execution(q,next_job,Event())
    def unexpected():
        pytest.fail("A valid stage was recomputed")
    new.pcm(unexpected)
    assert new.stage("diarization",unexpected)=={"version":1}
    assert new.stage("transcription",lambda:{"version":2})=={"version":2}
    assert new.reused==["prepare","diarization"]
    with pytest.raises(LeaseLost):
        attempt.stage("alignment",unexpected)


def test_worker_publish_and_retry_dead_letter(queue,ui_auth):
    q,identity,clock=queue
    user=identity("alpha")
    first=input_job(q,user)
    def processor(*args,execution,output_dir,**kwargs):
        execution.export(lambda:export_documents(transcript(),output_dir))
    worker=Worker(q,processor=processor)
    assert worker.run_one() and not worker.run_one()
    assert q.get(user,first).status=="completed"
    from src.access import Access
    workspace=AudioWorkspace(Access(q.accounts,user))
    assert "синтетика" in workspace.read(first,"txt").decode()
    with pytest.raises(Denied):
        AudioWorkspace(Access(q.accounts,identity("beta"))).read(first,"txt")
    second=input_job(q,user,b"another")
    def fail(*args,**kwargs):
        raise OSError("controlled write error")
    worker=Worker(q,processor=fail)
    for i in range(3):
        assert worker.run_one()
        clock[0]+=10
    assert q.get(user,second).status=="failed"
    q.retry(user,second)
    assert q.get(user,second).status=="queued"
    with pytest.raises(JobRejected):
        q.retry(user,second)


def test_restart_reuses_export_and_renders_only_published_result(queue):
    q,identity,clock=queue
    user=identity("alpha")
    key=input_job(q,user)
    first=q.claim("one")
    attempt=Execution(q,first,Event())
    original=attempt.export(lambda:export_documents(transcript(),attempt.output))
    assert q.get(user,key).result is None
    clock[0]+=4
    second=q.claim("two")
    new=Execution(q,second,Event())
    assert new.export(lambda:pytest.fail("valid export computed twice"))==original
    q.complete(second,*new.export_reference)
    assert q.get(user,key).status=="completed"
    assert new.reused==["export"]


def test_gpu_slot_held_by_an_independent_process(tmp_path):
    lock=tmp_path/"device.lock"
    code="from pathlib import Path; from src.audio_checkpoint import process_lock; import sys;\nwith process_lock(Path(sys.argv[1])): print('ready',flush=True); sys.stdin.buffer.read(1)"
    child=subprocess.Popen([sys.executable,"-B","-c",code,str(lock)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        assert child.stdout.readline()==b"ready\r\n" or child.poll() is None
        with pytest.raises(TimeoutError), process_lock(lock):
            pytest.fail("Second process obtained the device slot")
    finally:
        child.stdin.close()
        child.wait(timeout=8)
        child.stdout.close()
    with process_lock(lock):
        assert child.returncode==0


def test_task_deadline_and_retention_only_scratch(queue):
    from os import utime
    from src.retention import prune
    q,identity,clock=queue
    first=input_job(q,identity("alpha"))
    running=q.claim("worker")
    directory=q.attempt_root(running)/"rkmm_stage1_fixture"
    directory.mkdir(parents=True)
    file=directory/("audio_"+"0"*32+".wav")
    file.write_bytes(b"synthetic pcm")
    original=q.input_file(running)
    unknown=directory/"unmanaged.wav"
    unknown.write_bytes(b"leave intact")
    unrelated = directory / "original.wav"
    unrelated.write_bytes(b"unrelated recording")
    utime(unrelated, (100, 100))
    utime(file,(100,100))
    for _ in range(29):
        clock[0]+=2
        q.renew(running)
    clock[0]+=3
    with pytest.raises(LeaseLost):
        q.renew(running)
    q.cancel(identity("alpha"),first)
    assert q.claim("new") is None
    clock[0]+=9*86400
    assert prune(q.accounts,clock=q.clock)==(1,13)
    assert file.exists()
    assert prune(q.accounts,apply=True,clock=q.clock)==(1,13)
    assert not file.exists() and unknown.exists() and original.exists()
    assert unrelated.read_bytes() == b"unrelated recording"


def test_ffmpeg_rejects_audio_above_configured_duration(tmp_path):
    import wave
    from src.audio_processor import prepare_audio

    source=tmp_path/"limited.wav"
    with wave.open(str(source),"wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(b"\0" * (16000*2*2))
    with pytest.raises(ValueError,match="длительность"):
        prepare_audio(source,tmp_path/"work",max_duration=1)
    assert not list((tmp_path/"work").glob("*.wav"))


def test_cpu_worker_does_not_consume_cuda_job(queue, monkeypatch):
    q, identity, clock = queue
    monkeypatch.setattr(q, "disk_free", lambda: 10**12)
    user = identity("alpha")
    first = q.submit(user, "sample.wav", b"fixture", Settings(device="cuda"))
    clock[0] += 1
    second = input_job(q, user)
    assert q.claim("cpu", cpu_only=True).id == second
    assert q.get(user, first).status == "queued"


def test_slow_source_write_does_not_block_heartbeat(queue, monkeypatch):
    q, identity, _ = queue
    monkeypatch.setattr(q, "disk_free", lambda: 10**12)
    monkeypatch.setattr("src.audio_jobs.os.fsync", lambda _: q.beat("during-write"))
    assert input_job(q, identity("alpha"))


def test_export_limit_prevents_unreadable_publication(queue, monkeypatch):
    q, identity, _ = queue
    monkeypatch.setattr(q, "disk_free", lambda: 10**12)
    user = identity("alpha")
    key = input_job(q, user)
    monkeypatch.setattr("src.audio_checkpoint.MAX_SESSION_EXPORT", 1)

    def processor(*args, execution, output_dir, **kwargs):
        execution.export(lambda: export_documents(transcript(), output_dir))

    assert Worker(q, processor=processor).run_one()
    assert q.get(user, key).status == "failed"
    assert q.get(user, key).result is None


def test_cpu_only_stand_rejects_cuda_admission(queue, monkeypatch):
    q, identity, _ = queue
    monkeypatch.setenv("RKMMP_AUDIO_CPU_ONLY", "1")
    with pytest.raises(JobRejected, match="config"):
        q.submit(identity("alpha"), "fixture.wav", b"fixture", Settings(device="cuda"))


def test_invalid_checkpoint_is_not_reused(queue, monkeypatch):
    q, identity, clock = queue
    monkeypatch.setattr(q, "disk_free", lambda: 10**12)
    input_job(q, identity("alpha"))
    attempt = Execution(q, q.claim("first"), Event())
    attempt.stage("diarization", lambda: {})
    clock[0] += 4
    resumed = Execution(q, q.claim("other"), Event())
    assert resumed.stage("diarization", lambda: {"regular": []}, validate=lambda x: "regular" in x) == {"regular": []}
    assert not resumed.reused


def test_completed_pages_are_bounded_and_owner_scoped(queue, monkeypatch):
    from src.access import Access
    q, identity, clock = queue
    monkeypatch.setattr(q, "disk_free", lambda: 10**12)
    alpha = identity("alpha")
    first = input_job(q, alpha)
    with q.accounts.connection(write=True) as db:
        db.execute("UPDATE audio_jobs SET status='completed' WHERE id=?", (first,))
        for i in range(50):
            db.execute("""INSERT INTO audio_jobs
                (id,owner,request,status,max_attempts,settings,source_name,suffix,digest,
                 duration_limit,reserve,created,updated,ready)
                SELECT ?,owner,?,'completed',max_attempts,settings,source_name,suffix,digest,
                       duration_limit,reserve,created+1,updated,ready FROM audio_jobs WHERE id=?""",
                       (f"{i:032x}", str(i), first))
    workspace = AudioWorkspace(Access(q.accounts, alpha))
    assert workspace.job_count(completed_only=True) == 51
    assert len(workspace.completed()) == 50
    assert workspace.completed(offset=50) == (first,)
    assert not AudioWorkspace(Access(q.accounts, identity("beta"))).completed(offset=50)


def test_offline_cleanup_only_removes_registered_pending_upload(queue):
    from src.retention import prune
    from os import utime
    q, identity, clock = queue
    owner = q.accounts.principal(identity("alpha")).id
    with q.accounts.connection(write=True) as db:
        for i, filename in enumerate(("source.pending", "source.wav", "source.pending")):
            key = f"{i:032x}"
            home = q.job_root(owner, key)
            home.mkdir(parents=True)
            file = home / filename
            file.write_bytes(b"fixture")
            utime(file, (100, 100))
            if i != 2:
                db.execute("INSERT INTO audio_uploads VALUES (?,?,?,?)", (key, owner, 7, 100))
    clock[0] += 9 * 86400
    assert prune(q.accounts, clock=q.clock) == (1, 7)
    assert prune(q.accounts, clock=q.clock, apply=True) == (1, 7)
    assert not q.job_root(owner, "0"*32).exists()
    assert (q.job_root(owner, "0"*31+"1") / "source.wav").is_file()
    assert (q.job_root(owner, "0"*31+"2") / "source.pending").is_file()
    with q.accounts.connection() as db:
        assert db.execute("SELECT count(*) FROM audio_uploads").fetchone() == (0,)
    from src.backup import backup
    manifest = backup(q.accounts.root, q.accounts.root.parent / "snapshot")
    assert any(k.endswith("/source.wav") for k in manifest["files"])


def test_cpu_profile_cannot_retry_cuda_job(queue, monkeypatch):
    q, identity, _ = queue
    user = identity("alpha")
    monkeypatch.setattr(q, "disk_free", lambda: 10**12)
    key = q.submit(user, "sample.wav", b"fixture", Settings(device="cuda"))
    q.fail(q.claim("worker"), "worker")
    monkeypatch.setenv("RKMMP_AUDIO_CPU_ONLY", "1")
    with pytest.raises(JobRejected, match="config"):
        q.retry(user, key)
    assert q.get(user, key).status == "failed"


def test_manual_versions_do_not_overflow_job_pages(queue):
    from src.access import Access
    q, identity, _ = queue
    workspace = AudioWorkspace(Access(q.accounts, identity("alpha")))
    folder = workspace._folder("results")
    for i in range(52):
        target = folder / f"manual-{i:02}"
        target.mkdir(parents=True)
        (target / "transcript.json").write_text("{}", encoding="utf-8")
    assert workspace.result_count() == 52
    page = workspace.completed()
    next_page = workspace.completed(offset=50)
    assert len(page) == 50 and len(next_page) == 2
    assert not set(page).intersection(next_page)
