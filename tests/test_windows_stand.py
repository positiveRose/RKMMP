"""Native lifecycle guards and monitoring artifact provenance."""
from pathlib import Path
import socket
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
