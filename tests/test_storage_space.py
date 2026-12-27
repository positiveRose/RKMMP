"""Volume budgets and concurrent reservations without filling a real disk."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from config import Settings
from src.audio_jobs import AudioQueue, JobRejected
from src.job_worker import Worker
from src.storage_space import MIB, Requirement, SpaceError, check_space


@pytest.mark.parametrize("same", [True, False])
def test_volume_floors_and_additive_allocations(same):
    data, temp = Path("data"), Path("temp")
    targets = [Requirement(data, 100, 25), Requirement(temp, 80, 10)]
    identify = lambda path: "data" if same else path
    free = {data: 135 if same else 125, temp: 90}
    check_space(*targets, identify=identify, available=free.get)
    free[data] -= 1
    with pytest.raises(SpaceError):
        check_space(*targets, identify=identify, available=free.get)
    if not same:
        free[data] += 1
        free[temp] -= 1
        with pytest.raises(SpaceError):
            check_space(*targets, identify=identify, available=free.get)


@pytest.mark.parametrize("value", [-1, True, 1.5, None])
def test_invalid_space_values_are_rejected(value, tmp_path):
    with pytest.raises(ValueError):
        Requirement(tmp_path, value)
    with pytest.raises(SpaceError):
        check_space(Requirement(tmp_path, 1), available=lambda _: value)


def test_unknown_capacity_fails_closed(tmp_path):
    def missing(_):
        raise OSError("fixture")

    with pytest.raises(SpaceError, match="unavailable"):
        check_space(Requirement(tmp_path, 1), available=missing)


def test_disk_guard_and_recovery(ui_auth, monkeypatch):
    accounts, identity, _ = ui_auth
    queue = AudioQueue(accounts)
    queue.initialize()
    monkeypatch.setattr("src.audio_jobs.temporary_storage", lambda: Requirement(accounts.root, 2048 * MIB))
    user = identity("alpha")
    floor = queue.limits.reserve_mib * MIB
    free = [floor + queue.limits.workspace_bytes + 1]
    monkeypatch.setattr(queue, "disk_free", lambda: free[0])
    free[0] -= 1
    with pytest.raises(JobRejected, match="disk"):
        queue.submit(user, "sample.wav", b"x", Settings())
    free[0] += 1
    key = queue.submit(user, "sample.wav", b"x", Settings())
    free[0] = floor - 1
    worker = Worker(queue, processor=lambda *a, **k: pytest.fail("processing without reserve"))
    assert worker.run_one()
    assert queue.get(user, key).status == "retry_wait"
    assert queue.input_file(queue.get(user, key)).read_bytes() == b"x"


def test_concurrent_uploads_reserve_before_write(ui_auth, monkeypatch):
    accounts, identity, _ = ui_auth
    queue = AudioQueue(accounts)
    queue.initialize()
    monkeypatch.setattr("src.audio_jobs.temporary_storage", lambda: Requirement(accounts.root, 2048 * MIB))
    floor = queue.limits.reserve_mib * MIB
    monkeypatch.setattr(queue, "disk_free", lambda: floor + queue.limits.workspace_bytes + 1)
    writing, release = Event(), Event()

    def hold(_):
        writing.set()
        assert release.wait(10)

    monkeypatch.setattr("src.audio_jobs.os.fsync", hold)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(queue.submit, identity("alpha"), "one.wav", b"x", Settings())
        try:
            assert writing.wait(10)
            with pytest.raises(JobRejected, match="disk"):
                queue.submit(identity("beta"), "two.wav", b"y", Settings())
        finally:
            release.set()
        assert future.result()
    with accounts.connection() as db:
        assert db.execute("SELECT count(*) FROM audio_uploads").fetchone() == (0,)


def test_system_warning_is_not_admission_rejection(tmp_path, monkeypatch):
    from src import storage_space
    from types import SimpleNamespace

    monkeypatch.setattr(storage_space, "os", SimpleNamespace(name="nt", environ={"SystemRoot": str(tmp_path)}))
    monkeypatch.setattr(storage_space.shutil, "disk_usage", lambda _: SimpleNamespace(free=4 * 1024**3))
    assert storage_space.system_warning()
    check_space(Requirement(tmp_path, 2 * 1024**3), identify=lambda _: "work")


def test_separate_temp_space_blocks_readiness_and_reports_metric(ui_auth, monkeypatch, tmp_path):
    from src import storage_space
    from src.health import queue_metrics, readiness
    from types import SimpleNamespace

    accounts, _, _ = ui_auth
    queue = AudioQueue(accounts)
    queue.initialize()
    monkeypatch.setattr(queue, "disk_free", lambda: 10**12)
    monkeypatch.setattr("src.audio_jobs.temporary_storage", lambda: Requirement(tmp_path, 2048 * MIB))
    monkeypatch.setattr(storage_space.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    original = storage_space.check_space

    def separate(*requirements, **kwargs):
        return original(*requirements, identify=lambda p: p, **kwargs)

    monkeypatch.setattr("src.audio_jobs.check_space", separate)
    assert readiness("worker", queue)["storage"] == "low_space"
    assert "rkmmp_queue_storage_available 0" in queue_metrics(queue)
