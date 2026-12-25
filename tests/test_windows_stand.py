"""Native lifecycle guards and monitoring artifact provenance."""
import builtins
import os
import socket
import subprocess
import sys
from zipfile import ZipFile

import pytest

from src import windows_monitoring as monitoring
from src import windows_stand as stand


def test_status_matches_creation_time_and_refuses_reused_pid(monkeypatch):
    monkeypatch.setattr(stand, "fingerprint", lambda pid: "new" if pid == 321 else None)
    assert not stand.active({"pid":321,"created":"old"})
    assert stand.active({"pid":321,"created":"new"})
    assert not stand.active({"pid":9})


def test_port_preflight_reports_bound_owned_socket():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        sock.listen()
        with pytest.raises(RuntimeError, match="unavailable"):
            stand.require_ports({"fixture":sock.getsockname()[1]})


def test_archive_install_is_idempotent_and_rechecks_official_fixture(tmp_path, monkeypatch):
    root=tmp_path/"runtime"
    root.mkdir()
    source=tmp_path/"fixture.zip"
    with ZipFile(source,"w") as archive:
        archive.writestr("portable/prometheus.exe",b"fixture application, never executed")
        archive.writestr("portable/promtool.exe",b"fixture validator, never executed")
    archive_digest=monitoring.digest(source)
    monkeypatch.setitem(monitoring.PACKAGES,"prometheus",("fixture","https://github.com/fixture.zip",
                       archive_digest,"https://prometheus.io/download/"))
    monitoring.install(root,"prometheus",source)
    monitoring.install(root,"prometheus",source)
    paths=monitoring.installed(root,"prometheus")
    (paths["promtool"]).write_bytes(b"other fixture")
    with pytest.raises(ValueError,match="checksum mismatch"):
        monitoring.installed(root,"prometheus")


def test_archive_rejects_ambiguous_windows_names(tmp_path):
    source=tmp_path/"fixture.zip"
    with ZipFile(source,"w") as archive:
        archive.writestr("portable/WINDOWS-device.",b"fixture")
    with pytest.raises(ValueError,match="Unsafe path"):
        monitoring.extract(source,tmp_path/"unpacked")


def test_monitoring_manifest_rejects_bad_archive_before_extraction(tmp_path,monkeypatch):
    fixture=tmp_path/"mock.zip"
    fixture.write_bytes(b"wrong fixture")
    monkeypatch.setitem(monitoring.PACKAGES,"prometheus",("fixture","https://github.com/mock.zip",
                       "0"*64,"https://prometheus.io/download/"))
    home=tmp_path/"nested"
    home.mkdir()
    with pytest.raises(ValueError,match="official checksum"):
        monitoring.install(home,"prometheus",fixture)
    assert not (home/"prometheus-fixture").exists()

def test_oidc_readiness_requires_operational_transport(monkeypatch):
    from src import streamlit_auth

    real_import = builtins.__import__

    def partial_install(name, *args, **kwargs):
        if name == "authlib.integrations.starlette_client":
            raise ModuleNotFoundError("missing optional transport", name="httpx")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", partial_install)
    streamlit_auth.oidc_transport_available.cache_clear()
    try:
        assert not streamlit_auth.oidc_transport_available()
    finally:
        streamlit_auth.oidc_transport_available.cache_clear()


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects")
def test_windows_supervisor_job_cleans_descendant_on_exit():
    script = """
import subprocess, sys
from src.windows_stand import contain_native_processes, fingerprint
assert contain_native_processes()
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(child.pid, fingerprint(child.pid), flush=True)
"""
    from time import monotonic, sleep

    result = subprocess.run([sys.executable, "-c", script], capture_output=True,
                            text=True, check=True, timeout=15)
    pid, creation = result.stdout.split()
    assert creation != "None"
    deadline = monotonic() + 5.0
    while stand.fingerprint(int(pid)) == creation and monotonic() < deadline:
        sleep(.05)
    assert stand.fingerprint(int(pid)) != creation


@pytest.mark.skipif(os.name != "nt", reason="Windows directory ACL")
def test_grafana_private_folder_reopens_without_reapplying_acl(tmp_path):
    root = tmp_path / "grafana-private"
    assert monitoring.writable_private_folder(root) == root
    (root / "fixture").write_text("synthetic", encoding="ascii")
    assert monitoring.writable_private_folder(root) == root
    assert (root / "fixture").read_text(encoding="ascii") == "synthetic"


def test_grafana_prepares_external_data_paths_before_first_start(tmp_path, monkeypatch):
    executable = tmp_path / "verified" / "bin" / "grafana.exe"

    def create_private_folder(folder):
        folder.mkdir(exist_ok=True)
        return folder

    monkeypatch.setattr(monitoring, "installed", lambda *_: {"grafana": executable})
    monkeypatch.setattr(monitoring, "writable_private_folder", create_private_folder)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    _, _, env, _, _ = monitoring.monitor_services(tmp_path / "distribution", runtime,
                                                   stand.PORTS, "grafana")
    for folder in ("DATA", "LOGS", "PLUGINS", "PROVISIONING"):
        assert (runtime / "grafana" / folder.lower()).is_dir()
        assert env["GF_PATHS_" + folder] == str(runtime / "grafana" / folder.lower())
    assert env["GF_DATABASE_WAL"] == "true"
    (runtime / "grafana" / "data" / "grafana.db").touch()
    assert monitoring.monitor_services(tmp_path / "distribution", runtime,
                                      stand.PORTS, "grafana")[2]["GF_DATABASE_WAL"] == "true"

    legacy = tmp_path / "legacy"
    (legacy / "grafana" / "data").mkdir(parents=True)
    (legacy / "grafana" / "data" / "grafana.db").touch()
    assert "GF_DATABASE_WAL" not in monitoring.monitor_services(
        tmp_path / "distribution", legacy, stand.PORTS, "grafana")[2]


def test_shutdown_marker_prevents_a_launch(tmp_path, monkeypatch):
    from contextlib import ExitStack

    (tmp_path / "fixture.stop").touch()
    monkeypatch.setattr(stand.subprocess, "Popen", lambda *_a, **_kw: pytest.fail("launched after stop"))
    with ExitStack() as stack:
        managed = stand.Managed(tmp_path, {"token": "fixture"}, stack)
        with pytest.raises(InterruptedError, match="Startup stopped"):
            managed.launch("grafana", [], {}, (3000, "/api/health"))


def test_grafana_progress_excludes_previous_launch_and_incomplete_migration(tmp_path):
    log = tmp_path / "grafana.log"
    completed = b'logger=migrator t=now msg="Migration successfully executed"\n'
    log.write_bytes(completed)
    offset = log.stat().st_size
    assert stand.migration_progress(log, offset) == (offset, False)
    with log.open("ab") as stream:
        stream.write(b'logger=migrator t=now msg="Executing migration"\n')
    offset, progress = stand.migration_progress(log, offset)
    assert not progress
    with log.open("ab") as stream:
        stream.write(completed)
    assert stand.migration_progress(log, offset) == (log.stat().st_size, True)


def test_grafana_health_requires_ready_database(monkeypatch):
    for data, ready in [(b'{"database":"ok"}', True), (b'{"database":"error"}', False),
                        (b'{}', False), (b'not-json', False)]:
        monkeypatch.setattr(stand, "endpoint", lambda *_: data)
        assert stand.reachable(3000, "/api/health") is ready


@pytest.mark.parametrize("progress,ready_at,expected", [(False, 195, False), (True, 195, True),
                                                        (True, 320, False)])
def test_grafana_wait_is_bounded_by_current_migrations(tmp_path, monkeypatch, progress, ready_at, expected):
    from contextlib import ExitStack
    from types import SimpleNamespace

    (tmp_path / "logs").mkdir()
    clock = [0]
    monkeypatch.setattr(stand, "monotonic", lambda: clock[0])
    monkeypatch.setattr(stand, "sleep", lambda _: clock.__setitem__(0, clock[0] + 1))
    monkeypatch.setattr(stand, "reachable", lambda *_: clock[0] >= ready_at)
    from src import windows_monitoring_check as checks
    monkeypatch.setattr(checks, "grafana_provisioned", lambda *args, **kwargs: None)
    monkeypatch.setattr(stand, "migration_progress", lambda _, offset: (offset + 1, progress))
    monkeypatch.setattr(stand, "fingerprint", lambda _: "fixture")
    monkeypatch.setattr(stand.subprocess, "Popen", lambda *_a, **_kw: SimpleNamespace(pid=1, poll=lambda: None))
    with ExitStack() as stack:
        managed = stand.Managed(tmp_path, {"token": "fixture", "services": {}}, stack)
        args = ("grafana", [], {}, (3000, "/api/health"))
        if expected:
            managed.launch(*args)
            assert clock[0] == ready_at
        else:
            with pytest.raises(RuntimeError, match="ready"):
                managed.launch(*args)
            assert clock[0] == (stand.GRAFANA_MAX_SECONDS if progress else stand.GRAFANA_READY_SECONDS)


def test_monitoring_requires_five_consecutive_up_scrapes_per_target():
    from src.windows_monitoring_check import stable_targets

    history = [{"metric": {"job": f"rkmmp_{name}"}, "values": [[i * 15, "1"] for i in range(5)]}
               for name in ("audio", "rag", "worker")]
    assert stable_targets(history)
    assert stable_targets(history, now=65)
    assert not stable_targets(history, now=90)
    assert not stable_targets(history[:2] + history[:1])
    history[0]["values"][1][1] = "0"
    assert not stable_targets(history)
    history[0]["values"][1][1] = "1"
    history[0]["values"][-1][0] += 15
    assert not stable_targets(history)


def test_grafana_health_alone_cannot_signal_ready(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from types import SimpleNamespace

    (tmp_path / "logs").mkdir()
    clock = [0]
    monkeypatch.setattr(stand, "monotonic", lambda: clock[0])
    monkeypatch.setattr(stand, "sleep", lambda _: clock.__setitem__(0, clock[0] + 1))
    monkeypatch.setattr(stand, "reachable", lambda *_: True)
    monkeypatch.setattr(stand, "migration_progress", lambda _, offset: (offset, False))
    monkeypatch.setattr(stand, "fingerprint", lambda _: "fixture")
    monkeypatch.setattr(stand.subprocess, "Popen", lambda *_a, **_kw: SimpleNamespace(pid=1, poll=lambda: None))
    with ExitStack() as stack:
        managed = stand.Managed(tmp_path, {"token": "fixture", "services": {}}, stack)
        with pytest.raises(RuntimeError, match="provisioning"):
            managed.launch("grafana", [], {}, (3000, "/api/health"))
        assert clock[0] == stand.GRAFANA_READY_SECONDS

def test_grafana_provisioning_validates_datasource_and_dashboard(tmp_path, monkeypatch):
    from src import windows_monitoring_check as checks

    private = tmp_path / "grafana/private"
    private.mkdir(parents=True)
    (private / "bootstrap").write_bytes(b"synthetic")
    folder = tmp_path / "deploy/grafana/dashboards"
    folder.mkdir(parents=True)
    (folder / "test.json").write_text('{"uid":"sample","title":"Test","panels":[]}')
    monkeypatch.setattr(checks, "ROOT", tmp_path)
    responses = {
        "/api/datasources/uid/rkmmp-prom": b'{"type":"prometheus","url":"http://127.0.0.1:9090"}',
        "/api/datasources/proxy/uid/rkmmp-prom/api/v1/query?query=up": b'{"status":"success","data":{"result":[]}}',
        "/api/dashboards/uid/sample": b'{"dashboard":{"title":"Test","panels":[]}}',
    }
    monkeypatch.setattr(checks, "request", lambda port, path, *args, **kwargs: responses[path])
    checks.grafana_provisioned(tmp_path, 3000, prometheus_port=9090)
    with pytest.raises(ValueError, match="port"):
        checks.grafana_provisioned(tmp_path, 3000, prometheus_port=9091)
    responses["/api/dashboards/uid/sample"] = b'{"dashboard":{"title":"Different","panels":[]}}'
    with pytest.raises(ValueError, match="dashboard"):
        checks.grafana_provisioned(tmp_path, 3000)
    with pytest.raises(TimeoutError):
        checks.grafana_provisioned(tmp_path, 3000, deadline=0)
