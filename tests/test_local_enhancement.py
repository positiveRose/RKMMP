from dataclasses import replace
from io import BytesIO
import json
from threading import Event
import wave

import pytest
from starlette.testclient import TestClient

from config import Settings
from src.audio_checkpoint import Execution, checksum
from src.audio_enhancement import Enhancement
from src.audio_jobs import JobRejected
from src.local_preview import Upload, listen, recover_previews
from src.local_profile import create_profile
from src.local_session import COOKIE, LocalSession
from src.local_store import LocalStore
from src.pipeline import process_recording
from src.storage_space import DEFAULT_RESERVE, Requirement


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr("src.audio_jobs.temporary_storage", lambda: Requirement(tmp_path, DEFAULT_RESERVE))
    return LocalStore(*create_profile(tmp_path))


@pytest.fixture
def recording():
    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(b"\x10\x00\x02\x00" * 8000)
    return Upload(".wav", output.getvalue(), Enhancement(12))


def client(gate):
    token = gate.redeem(gate.issue().split("#")[-1].encode())
    return TestClient(gate, base_url=gate.origin, cookies={COOKIE: token}, client=("127.0.0.1", 50000)), token


def test_preview_and_download_are_private_and_bound_to_session(store, recording):
    info, level, before, after = listen(store, recording, 0)
    assert level.duration == 1 and level.quiet
    assert info.sample_rate == 16000 and before != after
    assert store.audio.job_count() == 0
    gate = LocalSession(None, store=store)
    owner, token = client(gate)
    other, _ = client(gate)
    key = gate.downloads.register(gate, token, recording)
    path = "/_local/download/" + key
    assert other.get(path).status_code == 404
    assert owner.get(path, headers={"Range": "bytes=0-9"}).status_code == 403
    response = owner.get(path)
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    with wave.open(BytesIO(response.content)) as wav:
        assert wav.getnframes() == 16000
    assert owner.get(path).status_code == 404
    assert not list((store.root / "tmp").glob("preview-*"))
    key = gate.downloads.register(gate, token, recording)
    gate.sessions[token] = 0
    assert owner.get("/_local/download/" + key).status_code == 403


def test_recover_only_registered_preview(store, recording):
    queue = store.audio.queue
    owner = store.access.principal().id
    with queue.scratch(store.access.identity, 1000) as key:
        root = store.root / "tmp"
        old = root / ("preview-" + key)
        old.mkdir(parents=True)
        (old / "source.wav").write_bytes(recording.payload)
        other = root / ("preview-" + "0" * 32)
        other.mkdir()
        (other / "source.wav").write_bytes(recording.payload)
        recover_previews(store)
        assert not old.exists() and (other / "source.wav").exists()
        with queue.accounts.connection() as db:
            assert not db.execute("SELECT id FROM local_previews WHERE owner=?", (owner,)).fetchall()


def test_preview_storage_and_errors_leave_no_files(store, recording, monkeypatch):
    queue = store.audio.queue
    with monkeypatch.context() as patch:
        patch.setattr(queue, "disk_free", lambda: 1)
        with pytest.raises(JobRejected, match="disk"):
            listen(store, recording, 0)
    with pytest.raises(ValueError):
        listen(store, replace(recording, payload=b"invalid"), 0)
    assert not list((store.root / "tmp").glob("preview-*"))
    with queue.accounts.connection() as db:
        assert not db.execute("SELECT id FROM local_previews").fetchall()


def test_job_identity_and_pipeline_use_the_same_verified_pcm(store, recording, monkeypatch):
    queue = store.audio.queue
    user = store.access.identity
    normal = Settings(device="cpu")
    processed = replace(normal, noise_reduction=12)
    assert "noise_reduction" not in normal.to_dict()
    assert Settings(**processed.to_dict()) == processed
    key = queue.submit(user, "sample.wav", recording.payload, processed)
    assert queue.submit(user, "sample.wav", recording.payload, processed) == key
    assert queue.submit(user, "sample.wav", recording.payload, normal) != key
    job = queue.claim("test")
    assert job.id == key
    source = queue.input_file(job)
    execution = Execution(queue, job, Event())
    model_inputs = []

    def infer(stage, audio, settings, *args, **kwargs):
        model_inputs.append(checksum(audio))
        if stage == "diarization":
            return {"regular": [], "exclusive": [], "device": "cpu"}
        return {"segments": [], "language": "ru", "device": "cpu", "compute_type": "int8"}

    monkeypatch.setattr("src.pipeline.run_stage", infer)
    data, _ = process_recording(source, processed, output_dir=execution.output, temporary_dir=execution.root,
                                execution=execution, source_name=job.source_name)
    queue.complete(job, *execution.export_reference)
    assert checksum(source) == job.digest
    assert model_inputs == [data.metadata["enhancement"]["sha256"]] * 2
    assert json.loads(job.settings)["noise_reduction"] == 12
    gate = LocalSession(None, store=store)
    owner, _ = client(gate)
    path = "/_local/cleaned/" + key
    response = owner.get(path, headers={"Range": "bytes=0-31"})
    assert response.status_code == 206 and response.content.startswith(b"RIFF")
    assert owner.get("/_local/recording/" + key).content == recording.payload
    (execution.root / "prepared.wav").write_bytes(b"invalid")
    assert owner.get(path).status_code == 404
    source.unlink()
    assert owner.get(path).status_code == 404


def test_revoking_session_stops_next_media_chunk(store):
    import asyncio

    gate = LocalSession(None, store=store)
    _, token = client(gate)
    sent = []

    async def send(message):
        sent.append(message)
        gate.sessions[token] = 0

    async def stream():
        checked = gate.media_sender(token, send)
        await checked({"type": "http.response.start"})
        with pytest.raises(ConnectionAbortedError):
            await checked({"type": "http.response.body", "body": b"next"})

    asyncio.run(stream())
    assert len(sent) == 1
