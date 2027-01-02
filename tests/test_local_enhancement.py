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
    peaks = gate.waveforms(key, cleaned=True)
    assert set(peaks) == {"recording", "cleaned"}
    assert len(peaks["recording"]) == len(peaks["cleaned"]) == 512
    assert all(v == pytest.approx(16 / 32768, abs=.00005) for v in peaks["recording"])
    response = owner.get(path, headers={"Range": "bytes=0-31"})
    assert response.status_code == 206 and response.content.startswith(b"RIFF")
    assert owner.get("/_local/recording/" + key).content == recording.payload
    original_path = "/_local/recording/" + key
    for value, expected in (("bytes=-10", recording.payload[-10:]), ("bytes=4-", recording.payload[4:])):
        result = owner.get(original_path, headers={"Range": value})
        assert result.status_code == 206 and result.content == expected
    head = owner.head(original_path, headers={"Range": "bytes=3-9"})
    assert head.status_code == 206 and head.headers["content-length"] == "7" and not head.content
    for value in ("", "bytes=0-1,2-3", "bytes=-0", "bytes=999999-", "bytes=9-3", "bytes=--1"):
        result = owner.get(original_path, headers={"Range": value})
        assert result.status_code == 416 and not result.content
        assert result.headers["content-range"] == f"bytes */{len(recording.payload)}"
    for method in (owner.get, owner.head):
        stale = method(original_path, headers={"Range": "bytes=1-2", "If-Range": '"stale"'})
        assert stale.status_code == 200 and stale.headers["content-length"] == str(len(recording.payload))
    original = gate.recording

    def replace_before_delivery(*args, **kwargs):
        response = original(*args, **kwargs)
        replacement = source.with_suffix(".other")
        replacement.write_bytes(b"X" * len(recording.payload))
        replacement.replace(source)
        return response

    with monkeypatch.context() as patch:
        patch.setattr(gate, "recording", replace_before_delivery)
        response = owner.get(original_path, headers={"Range": "bytes=0-31"})
        assert (response.status_code, response.content) in [(404, b""), (206, recording.payload[:32])]
    source.write_bytes(recording.payload)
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


def test_preview_recovery_after_cleanup_failure(store, recording, monkeypatch):
    from src.backup import _source_files
    with monkeypatch.context() as patch:
        def locked(_):
            raise PermissionError("locked")
        patch.setattr("src.local_preview._clean", locked)
        with pytest.raises(PermissionError):
            listen(store, recording, 0)
    with pytest.raises(ValueError, match="pending uploads"):
        list(_source_files(store.access.accounts))
    assert list((store.root / "tmp").glob("preview-*"))
    recover_previews(store)
    assert not list((store.root / "tmp").glob("preview-*"))
    assert list(_source_files(store.access.accounts))


def test_dead_download_references_cannot_block_new_upload(store, recording):
    gate = LocalSession(None, store=store)
    _, token = client(gate)
    for _ in range(5):
        gate.downloads.register(gate, token, replace(recording))
    gate.downloads.register(gate, token, recording)
    assert len(gate.downloads.pending) == 1


@pytest.mark.parametrize("ext", ["txt", "docx", "json"])
def test_damage_rejected_before_delivery(store, recording, ext):
    from src.document_export import export_documents
    from src.models import Dialogue, AlignedSegment

    queue = store.audio.queue
    key = queue.submit(store.access.identity, "sample.wav", recording.payload, Settings())
    job = queue.claim("test")
    execution = Execution(queue, job, Event())
    dialogue = Dialogue("sample.wav", "ru", 1, "2026-01-01T00:00:00Z", {"A": "Иван"},
                        [AlignedSegment(0, .5, "A", "Да")])
    execution.export(lambda: export_documents(dialogue, execution.output))
    queue.complete(job, *execution.export_reference)
    rev = store.save_draft(key, 0, {"0": {"text": "Нет"}})
    from src.local_editor import materialize
    manual = store.publish(key, materialize(dialogue, store.draft(key)[1]), rev)
    assert store.audio.result(manual).segments[0].text == "Нет"
    for ref in (key, manual):
        target = store.audio._file(ref, ext)
        data = target.read_bytes()
        before, after = ("Да", "Но") if ref == key else ("Нет", "Так")
        damaged = b"XX" + data[2:] if ext == "docx" else data.replace(before.encode(), after.encode())
        assert len(damaged) == len(data) and data != damaged
        target.write_bytes(damaged)
        with pytest.raises(ValueError, match="повреждена"):
            store.audio.read(ref, ext)
        if ext == "json":
            with pytest.raises(ValueError, match="повреждена"):
                store.index(ref)
        target.write_bytes(data)
        assert store.audio.read(ref, ext) == data


def test_cancelled_job_requires_explicit_retry(store, recording):
    queue = store.audio.queue
    identity = store.access.identity
    key = queue.submit(identity, "sample.wav", recording.payload, Settings())
    queue.cancel(identity, key)
    assert queue.submit(identity, "sample.wav", recording.payload, Settings()) == key
    assert queue.claim("test") is None
    queue.retry(identity, key)
    assert queue.get(identity, key).status == "queued"
    with pytest.raises(JobRejected):
        queue.retry(identity, key)
    assert queue.claim("test").id == key
    assert queue.count(identity) == 1

def test_owner_revocation_stops_remaining_chunks(store):
    import asyncio

    gate = LocalSession(None, store=store)
    _, token = client(gate)
    sent = []

    async def send(message):
        sent.append(message)
        with store.access.accounts.connection(write=True) as db:
            db.execute("UPDATE users SET active=0")

    async def stream():
        checked = gate.media_sender(token, send)
        await checked({"type": "http.response.start"})
        with pytest.raises(ConnectionAbortedError):
            await checked({"type": "http.response.body", "body": b"next"})

    asyncio.run(stream())
    assert len(sent) == 1 and gate.valid(token)


def test_preview_collision_preserves_foreign_file(store, recording, monkeypatch):
    from uuid import UUID

    fixed = UUID(int=1)
    monkeypatch.setattr("src.audio_jobs.uuid4", lambda: fixed)
    folder = store.root / "tmp" / ("preview-" + fixed.hex)
    folder.mkdir(parents=True)
    (folder / "source.wav").write_bytes(recording.payload)
    with pytest.raises(FileExistsError):
        listen(store, recording, 0)
    recover_previews(store)
    assert (folder / "source.wav").read_bytes() == recording.payload


def test_null_digest_is_not_a_legacy_version(store):
    from src.models import Dialogue, AlignedSegment

    dialogue = Dialogue("a.wav", "ru", 1, "2026-01-01T00:00:00Z", {"A": "Иван"},
                        [AlignedSegment(0, .5, "A", "Да")])
    from src.document_export import export_documents

    ref = export_documents(dialogue, store.access.directory() / "results")["json"].parent.name
    saved = store.audio.save(ref, dialogue)
    path = store.audio._file(saved, "txt")
    manifest = path.parent / "transcript.sha256.json"
    hashes = json.loads(manifest.read_bytes())
    hashes["txt"] = None
    manifest.write_text(json.dumps(hashes), encoding="utf8")
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError):
        store.audio.read(saved, "txt")
    for value in (None, [], {}, {"txt": "a" * 64}):
        manifest.write_text(json.dumps(value), encoding="utf8")
        with pytest.raises(ValueError):
            store.audio.read(saved, "txt")


def test_old_video_checkpoint_is_not_reused(store, recording):
    queue = store.audio.queue
    key = queue.submit(store.access.identity, "video.mp4", recording.payload, Settings())
    job = queue.claim("test")
    first = Execution(queue, job, Event())
    first.context.pop("media_timeline_revision", None)
    old = first.root / "old.wav"
    old.write_bytes(recording.payload)
    first.pcm(lambda: (old, 1))
    queue.fail(job, "worker")
    queue.retry(store.access.identity, key)
    second = Execution(queue, queue.claim("test"), Event())
    new = second.root / "new.wav"
    new.write_bytes(recording.payload)
    _, duration = second.pcm(lambda: (new, 2))
    assert duration == 2 and not second.reused


@pytest.mark.parametrize("suffix", [".mp4", ".mkv"])
@pytest.mark.parametrize("legacy", [False, True])
def test_video_playback_requires_matching_checkpoint_timeline(store, recording, suffix, legacy):
    from hashlib import sha256
    from src.document_export import export_documents
    from src.models import Dialogue, AlignedSegment

    queue = store.audio.queue
    settings = Settings(noise_reduction=12)
    request = None
    if legacy:
        encoded = json.dumps(settings.to_dict(), sort_keys=True, ensure_ascii=False)
        request = sha256((sha256(recording.payload).hexdigest() + suffix + encoded).encode()).hexdigest()
    key = queue.submit(store.access.identity, "video" + suffix, recording.payload, settings, request=request)
    job = queue.claim("test")
    execution = Execution(queue, job, Event())
    if legacy:
        execution.context.pop("media_timeline_revision")
    audio = execution.root / "filtered.wav"
    filtered = recording.payload[:-2] + b"\x01\x00"
    original = recording.payload[:-2] + b"\x03\x00"
    audio.write_bytes(filtered)
    if suffix == ".mkv":
        (execution.root / "original.wav").write_bytes(original)
    pcm, duration = execution.pcm(lambda: (audio, 1))
    dialogue = Dialogue(job.source_name, "ru", duration, "2026-01-01T00:00:00Z", {"A": "Иван"},
                        [AlignedSegment(0, .5, "A", "Проверка")],
                        metadata={"enhancement": {"revision": 1, "sha256": checksum(pcm), "noise_reduction": 12,
                                                  "normalize_volume": False, "remove_hum": False}})
    execution.export(lambda: export_documents(dialogue, execution.output))
    queue.complete(job, *execution.export_reference)
    owner, _ = client(LocalSession(None, store=store))
    for kind in ("recording", "cleaned"):
        response = owner.get(f"/_local/{kind}/{key}")
        assert response.status_code == (404 if legacy else 200)
        if not legacy:
            expected = filtered if kind == "cleaned" else original if suffix == ".mkv" else recording.payload
            assert response.content == expected
            part = owner.get(f"/_local/{kind}/{key}", headers={"Range": "bytes=-2"})
            assert part.status_code == 206 and part.content == expected[-2:]
    current = queue.submit(store.access.identity, job.source_name, recording.payload, settings)
    assert (current != key) == legacy
    assert queue.submit(store.access.identity, job.source_name, recording.payload, settings) == current
    assert store.audio.result(key).segments[0].text == "Проверка"
    assert queue.input_file(job).read_bytes() == recording.payload


def test_backup_checks_original_mkv_track(store, recording, tmp_path):
    from src.backup import backup, restore

    queue = store.audio.queue
    queue.submit(store.access.identity, "video.mkv", recording.payload, Settings(noise_reduction=12))
    job = queue.claim("test")
    execution = Execution(queue, job, Event())
    original = execution.root / "original.wav"
    original.write_bytes(recording.payload)
    filtered = execution.root / "filtered.wav"
    filtered.write_bytes(recording.payload)
    execution.pcm(lambda: (filtered, 1))
    queue.fail(job, "worker")
    backup(queue.accounts.root, tmp_path / "intact")
    restore(tmp_path / "intact", tmp_path / "restored")
    assert (tmp_path / "restored" / original.relative_to(queue.accounts.root)).read_bytes() == recording.payload
    original.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        backup(queue.accounts.root, tmp_path / "bad")

def test_backup_rejects_preexisting_damage_in_manual_version(store, tmp_path):
    from src.backup import backup
    from src.document_export import export_documents
    from src.models import Dialogue, AlignedSegment

    dialogue = Dialogue("a.wav", "ru", 1, "2026-01-01T00:00:00Z", {"A": "Иван"},
                        [AlignedSegment(0, .5, "A", "Да")])
    ref = export_documents(dialogue, store.access.directory() / "results")["json"].parent.name
    saved = store.audio.save(ref, dialogue)
    path = store.audio._file(saved, "txt")
    path.write_bytes(path.read_bytes().replace("Да".encode(), "Но".encode()))
    with pytest.raises(ValueError, match="checksum"):
        backup(store.access.accounts.root, tmp_path / "damaged")


@pytest.mark.parametrize("ext", ["txt", "json"])
@pytest.mark.parametrize("operation", ["read", "backup", "retry"])
def test_missing_export_manifest_cannot_downgrade_new_version(store, tmp_path, ext, operation):
    from src.backup import backup
    from src.document_export import export_documents
    from src.models import Dialogue, AlignedSegment

    dialogue = Dialogue("a.wav", "ru", 1, "2026-01-01T00:00:00Z", {"A": "Иван"},
                        [AlignedSegment(0, .5, "A", "Да")])
    ref = export_documents(dialogue, store.access.directory() / "results")["json"].parent.name
    saved = store.audio.save(ref, dialogue, revision_id="a" * 32)
    path = store.audio._file(saved, ext)
    (path.parent / "transcript.sha256.json").unlink()
    path.write_bytes(path.read_bytes().replace("Да".encode(), "Но".encode()))
    if operation == "read":
        with pytest.raises(ValueError):
            store.audio.read(saved, ext)
    elif operation == "backup":
        with pytest.raises(ValueError, match="checksum"):
            backup(store.access.accounts.root, tmp_path / "damaged")
    else:
        with pytest.raises(ValueError):
            store.audio.save(ref, dialogue, revision_id="a" * 32)


def test_nonfinite_samples_do_not_hide_waveform_peaks(tmp_path):
    import numpy as np
    import soundfile as sf
    from hashlib import sha256
    from src.local_session import RecordingResponse

    path = tmp_path / "invalid.wav"
    samples = np.ones(1024, dtype="float32")
    samples[0] = np.nan
    sf.write(path, samples, 16000, subtype="FLOAT")
    data = path.read_bytes()
    response = RecordingResponse(path, sha256(data).hexdigest(), len(data), "audio/wav")
    with pytest.raises(ValueError):
        response.waveform()
