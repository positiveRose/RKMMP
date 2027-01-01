"""Functional security checks with synthetic identities, documents and media."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from time import time
from zipfile import ZipFile

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from config import Settings
from src import observability, streamlit_auth
from src.access import Access, Accounts, Denied, Identity
from src.admin import assign, quarantine_inventory, snapshot_legacy
from src.document_export import export_documents
from src.models import AlignedSegment, Dialogue
from src.rag.documents import load_document
from src.rag.search import SearchFilter
from src.rag.store import SCHEMA_VERSION, Store
from src.workspaces import AudioWorkspace, RagWorkspace

ROOT = Path(__file__).resolve().parents[1]
A_MARKER = "alpha birch ledger"
B_MARKER = "beta cedar registry"


@pytest.fixture
def subjects(ui_auth):
    accounts, identity, _ = ui_auth
    return accounts, *(Access(accounts, identity(name)) for name in ("alpha", "beta", "operator"))


def view(entry="rag_app.py"):
    return AppTest.from_file(ROOT / entry, default_timeout=30).run()


def next_widget(widgets, label):
    return next(widget for widget in widgets if widget.label.startswith(label))


def scoped_document(store, text, name="same.txt"):
    return store.put(name, text.encode())[0]


def dialogue(text, name="same.wav"):
    return Dialogue(name, "ru", 5, "fixture", {"S0": "Фикстура"},
                    [AlignedSegment(1, 3, "S0", text)])


def test_roles_live_revoke_and_last_admin(subjects):
    registry, alpha, beta, admin = subjects
    key = alpha.principal().id
    with pytest.raises(Denied):
        registry.users(alpha.identity)
    with pytest.raises(Denied):
        registry.add(alpha.identity, admin.identity.issuer, "third", "USER")
    with pytest.raises(Denied):
        registry.bootstrap(admin.identity.issuer, "other")
    with pytest.raises(Denied):
        registry.update(admin.identity, admin.principal().id, role="USER", active=True)
    registry.update(admin.identity, key, role="ADMIN", active=True)
    assert alpha.principal().role == "ADMIN"
    assert len(registry.users(alpha.identity)) == 3
    registry.update(admin.identity, key, role="USER", active=False)
    with pytest.raises(Denied, match="Access denied"):
        alpha.principal()
    with pytest.raises(Denied):
        registry.recent_audit(beta.identity)
    rows = registry.recent_audit(admin.identity)
    assert {row[3] for row in rows} == {"bootstrap", "create", "update"}
    assert all(len(row[5]) == 32 and row[4] == "success" for row in rows)
    registry.update(admin.identity, key, role="USER", active=True)
    assert alpha.principal().role == "USER"


def test_identification_requires_verified_issuer_subject_and_expiration(subjects):
    registry, alpha, _, _ = subjects
    valid = dict(iss=alpha.identity.issuer, sub=alpha.identity.subject, iat=time() - 3, exp=time() + 10)
    for changed in ({"iss":"https://other.invalid"}, {"sub":""}, {"exp":"tomorrow"}, {"iat":float("inf")}):
        with pytest.raises(Denied):
            Identity.from_claims(valid | changed, alpha.identity.issuer)
    with pytest.raises(Denied) as expired:
        registry.principal(replace(alpha.identity, expires=0))
    assert expired.value.reason == "expired"
    with pytest.raises(Denied):
        registry.principal(replace(alpha.identity, subject="unregistered"))


@pytest.mark.parametrize("entry", ["rag_app.py", "app.py"])
def test_missing_identity_or_config_keeps_ui_closed(entry, ui_auth, monkeypatch):
    _, _, state = ui_auth
    state["identity"] = None
    at = view(entry)
    assert not at.exception and not at.file_uploader
    assert next_widget(at.button, "Войти")
    monkeypatch.setattr(streamlit_auth, "oidc_configured", lambda: False)
    at.run()
    assert not at.exception and not at.file_uploader and not at.button


def test_login_is_explicit_logout_clears_state_and_provider_errors_are_redacted(ui_auth, monkeypatch):
    _, identity, state = ui_auth
    monkeypatch.setattr(observability, "_registry", observability.Registry())
    monkeypatch.setenv("RKMMP_METRICS", "1")
    state["identity"] = None
    at = view()
    at.run()
    assert 'rkmmp_authentication_attempts_total 1' not in observability._registry.render()

    def unavailable():
        raise OSError("provider diagnostic must remain private")

    monkeypatch.setattr("streamlit.login", unavailable)
    next_widget(at.button, "Войти").click().run()
    assert "временно недоступен" in at.error[0].value
    assert "diagnostic" not in repr(at.error)
    assert 'rkmmp_authentication_attempts_total 1' in observability._registry.render()
    state["identity"] = identity("alpha")
    at.run()
    at.session_state["cached_private_document"] = A_MARKER
    monkeypatch.setattr("streamlit.logout", unavailable)
    next_widget(at.button, "Выйти").click().run()
    assert "cached_private_document" not in at.session_state and not at.file_uploader
    at.run()
    assert not at.file_uploader


def test_search_defaults_to_five_results(ui_auth, monkeypatch):
    monkeypatch.delenv("RKMMP_RAG_E5", raising=False)
    at = view()
    slider = next_widget(at.slider, "Число результатов")
    assert slider.value == 5
    slider.set_value(10)
    next_widget(at.text_input, "Вопрос").input("ledger")
    next_widget(at.button, "Найти").click().run()
    assert next_widget(at.slider, "Число результатов").value == 10


def test_revocation_and_identity_change_remove_rendered_search(ui_auth, monkeypatch):
    registry, identity, state = ui_auth
    monkeypatch.delenv("RKMMP_RAG_E5", raising=False)
    owner = Access(registry, identity("alpha"))
    scoped_document(RagWorkspace(owner), A_MARKER, "alpha.txt")
    scoped_document(RagWorkspace(Access(registry, identity("beta"))), B_MARKER, "beta.txt")
    at = view()
    next_widget(at.text_input, "Вопрос").input("ledger")
    next_widget(at.button, "Найти").click().run()
    assert any(A_MARKER in x.value for x in at.code)
    state["identity"] = identity("beta")
    at.run()
    assert "search_result" not in at.session_state and not at.code
    assert any("beta.txt" in x.value for x in at.text)
    state["identity"] = identity("alpha")
    at.run()
    key = owner.principal().id
    registry.update(identity("operator"), key, role="USER", active=False)
    at.run()
    assert not at.exception and not at.file_uploader
    assert all("alpha.txt" not in x.value for x in at.text)
    assert "search_result" not in at.session_state


def test_demo_is_loopback_read_only_and_does_not_open_store(ui_auth, monkeypatch):
    registry, _, _ = ui_auth
    monkeypatch.setenv("RKMMP_AUTH_MODE", "demo")
    public = view()
    assert "синтетические" in public.info[0].value
    assert not public.file_uploader and not (registry.root / "users").exists()
    get_option = streamlit_auth.streamlit_config.get_option
    monkeypatch.setattr(streamlit_auth.streamlit_config, "get_option",
                        lambda key: "0.0.0.0" if key == "server.address" else get_option(key))
    public.run()
    assert not public.file_uploader and not public.button
    assert "синтетические" not in public.info[0].value


def test_transport_rejects_shared_message_cache(ui_auth, monkeypatch):
    get_option = streamlit_auth.streamlit_config.get_option
    monkeypatch.setattr(streamlit_auth.streamlit_config, "get_option",
                        lambda key: 1 if key == "global.minCachedMessageSize" else get_option(key))
    at = view()
    assert not at.exception and not at.file_uploader
    assert "конфигурация" in at.error[0].value


class FixedEmbeddings:
    model_id = "fixture"
    revision = "test"
    dimension = 2

    def encode(self, texts, usage):
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))


@pytest.mark.parametrize("method", ["BM25", "Dense", "Hybrid"])
def test_all_retrieval_modes_only_rank_own_corpus(method, subjects):
    _, alpha, beta, admin = subjects
    left, right, supervisor = map(RagWorkspace, (alpha, beta, admin))
    a = left.put("same.json", json.dumps(dialogue(A_MARKER).to_dict()).encode())[0]
    b = right.put("same.json", json.dumps(dialogue(B_MARKER).to_dict()).encode())[0]
    assert supervisor.documents() == ()
    assert left.versions(b.id) == right.versions(a.id) == ()
    assert not left.delete(b.id, b.version)
    with pytest.raises(Denied):
        left.put("same.txt", b"unrelated", b.id, b.version)

    def verify(side, allowed, foreign, own_marker, other_marker):
        scope = SearchFilter(document_id=allowed.id, version=allowed.version, speaker="S0", interval=(1, 3))
        args = (method, 5)
        snap, hits = side.search(own_marker, *args, scope, FixedEmbeddings())
        side.verify(snap)
        assert hits and all(h.chunk.document_id == allowed.id and own_marker in h.chunk.text for h in hits)
        _, all_hits = side.search(A_MARKER + " " + B_MARKER, *args, SearchFilter(), FixedEmbeddings())
        assert all(other_marker not in h.chunk.text and h.chunk.document_id == allowed.id for h in all_hits)
        _, empty = side.search(own_marker, *args, SearchFilter(document_id=foreign.id), FixedEmbeddings())
        assert not empty

    with ThreadPoolExecutor(max_workers=2) as pool:
        a_result = pool.submit(verify, left, a, b, A_MARKER, B_MARKER)
        b_result = pool.submit(verify, right, b, a, B_MARKER, A_MARKER)
        a_result.result()
        b_result.result()


def test_rag_citations_and_mock_http_payload_are_scoped(ui_auth, monkeypatch, tmp_path):
    registry, identity, state = ui_auth
    for subject, marker in (("alpha", A_MARKER), ("beta", B_MARKER)):
        scoped_document(RagWorkspace(Access(registry, identity(subject))), marker)
    monkeypatch.setenv("RKMMP_RAG_PROVIDER", "deepseek")
    monkeypatch.delenv("RKMMP_RAG_E5", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic provider credential".replace(" ", "-"))
    policy = tmp_path / "policy.json"
    policy.write_text('{"max_attempts":8,"max_usd":"1","input_usd_per_million":"1","output_usd_per_million":"1"}')
    monkeypatch.setenv("RKMMP_DEEPSEEK_POLICY", str(policy))
    monkeypatch.setenv("RKMMP_DEEPSEEK_LEDGER", str(tmp_path / "isolated-ledger.sqlite"))
    seen = []

    def fixture_http(_, request, timeout):
        seen.append(json.loads(request.data))
        result = dict(status="answered", claims=[dict(text="Синтетический ответ.", source_ids=["S1"])], missing=[])
        return BytesIO(json.dumps(dict(choices=[dict(message={"content":json.dumps(result)},finish_reason="stop")],
            usage=dict(prompt_tokens=64,completion_tokens=12))).encode())

    monkeypatch.setattr("urllib.request.OpenerDirector.open", fixture_http)
    for subject, own, remote in (("alpha", A_MARKER, B_MARKER), ("beta", B_MARKER, A_MARKER)):
        state["identity"] = identity(subject)
        at = view()
        next_widget(at.text_input, "Вопрос").input("ledger registry")
        next_widget(at.checkbox, "Сгенерировать").check()
        next_widget(at.checkbox, "Разрешаю").check()
        next_widget(at.button, "Найти").click().run()
        payload = json.dumps(seen[-1], ensure_ascii=False)
        assert own in payload and remote not in payload
        assert any("Источник S1" in widget.value for widget in at.subheader)
        assert any(own in widget.value for widget in at.code)
        assert all(remote not in widget.value for widget in at.code)
    assert len(seen) == 2


def test_audio_upload_export_and_restore_paths_are_isolated(subjects, monkeypatch):
    _, alpha, beta, admin = subjects
    left, right, supervisor = map(AudioWorkspace, (alpha, beta, admin))
    sources = []
    def worker(source, settings, progress, *, source_name, output_dir, temporary_dir):
        marker = source.read_bytes().decode()
        sources.append((source, output_dir, temporary_dir))
        result = dialogue(marker, source_name)
        return result, export_documents(result, output_dir)

    monkeypatch.setattr("src.workspaces.process_recording", worker)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(left.record, "same.wav", A_MARKER.encode(), Settings())
        b = pool.submit(right.record, "same.wav", B_MARKER.encode(), Settings())
        refs = a.result(), b.result()
    assert sources[0][0] != sources[1][0]
    assert all(source.name == "source.wav" for source, _, _ in sources)
    assert all(output.parent == source.parents[2] == tmp.parent for source, output, tmp in sources)
    assert supervisor.completed() == ()
    for side, own, remote, marker in ((left, *refs, A_MARKER), (right, *reversed(refs), B_MARKER)):
        assert side.completed() == (own,)
        assert side.result(own).segments[0].text == marker
        assert marker.encode() in side.read(own, "txt")
        with ZipFile(BytesIO(side.read(own, "docx"))) as docx:
            assert marker.encode() in docx.read("word/document.xml")
        with pytest.raises(Denied):
            side.read(remote, "json")
        with pytest.raises(Denied):
            side.save(remote, dialogue(marker))


def test_opt_in_audio_download_is_inline_and_rechecked(ui_auth):
    registry, identity, state = ui_auth
    alpha = Access(registry, identity("alpha"))
    export_documents(dialogue(A_MARKER), alpha.directory() / "results")
    at = view("app.py")
    next_widget(at.button, "Открыть").click().run()
    next_widget(at.button, "Подготовить TXT").click().run()
    assert len(at.get("iframe")) == 1
    assert "/media/" not in at.get("iframe")[0].proto.srcdoc
    registry.update(identity("operator"), alpha.principal().id, role="USER", active=False)
    at.run()
    assert not at.exception and not at.get("iframe") and "reference" not in at.session_state


def test_schema_upgrade_quarantine_and_explicit_migration_are_repeatable(subjects, tmp_path):
    registry, alpha, beta, _ = subjects
    old_path = tmp_path / "legacy.sqlite"
    r = Store(old_path)
    original, _ = r.put(load_document("original.txt", b"first revision"))
    with sqlite3.connect(old_path) as db:
        db.execute("DROP TABLE document_versions")
        db.execute("PRAGMA user_version=1")
    snapshot, count = snapshot_legacy(registry, old_path)
    assert count == 1 and quarantine_inventory(registry, snapshot) == [(original.id, original.version)]
    assert RagWorkspace(alpha).documents() == RagWorkspace(beta).documents() == ()
    with sqlite3.connect(old_path) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (1,)
    assert assign(registry, snapshot, original.id, alpha.principal().id)
    assert not assign(registry, snapshot, original.id, alpha.principal().id)
    with pytest.raises(Denied):
        assign(registry, snapshot, original.id, beta.principal().id)
    assert RagWorkspace(beta).versions(original.id) == ()

    upgraded = Store(old_path)
    revised, _ = upgraded.put(load_document("revised.txt", b"second revision", original.id),
                             replace_version=original.version)
    assert upgraded.versions(original.id) == (revised, original)
    with sqlite3.connect(old_path) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (SCHEMA_VERSION,)


def test_migration_write_failure_keeps_original_and_blocks_other_owner(subjects, tmp_path, monkeypatch):
    registry, alpha, beta, _ = subjects
    origin = tmp_path / "source.sqlite"
    legacy, _ = Store(origin).put(load_document("fixture.txt", b"safe source"))
    identifier, _ = snapshot_legacy(registry, origin)
    match = alpha.principal().id
    real = Store._connection

    def refuse(connection, write=False, **kwargs):
        if write and match in connection.path.parts:
            raise OSError("synthetic filesystem failure")
        return real(connection, write=write, **kwargs)

    with monkeypatch.context() as override:
        override.setattr(Store, "_connection", refuse)
        with pytest.raises(OSError):
            assign(registry, identifier, legacy.id, match)
    assert Store(origin).documents() == (legacy,)
    with pytest.raises(Denied):
        assign(registry, identifier, legacy.id, beta.principal().id)
    assert assign(registry, identifier, legacy.id, match)
    assert RagWorkspace(alpha).versions(legacy.id) == (legacy,)


def test_revocation_after_workspace_creation_is_checked_again(subjects):
    registry, alpha, _, admin = subjects
    key = alpha.principal().id
    workspace = RagWorkspace(alpha)
    workspace.put("fixture.txt", A_MARKER.encode())
    registry.update(admin.identity, key, role="USER", active=False)
    for operation in (workspace.documents, lambda: workspace.search("birch", "BM25", 5, SearchFilter()),
                      lambda: AudioWorkspace(alpha).completed()):
        with pytest.raises(Denied):
            operation()


def test_security_metrics_do_not_contain_claims_or_document_markers(ui_auth, monkeypatch):
    registry, identity, current = ui_auth
    monkeypatch.setenv("RKMMP_METRICS", "1")
    monkeypatch.setattr(observability, "_registry", observability.Registry())
    actor = identity("operator")
    registry.add(actor, actor.issuer, "internal fixture".replace(" ", "-"), "USER")
    current["identity"] = replace(identity("alpha"), expires=0)
    at = view()
    at.run()
    rendered = observability._registry.render()
    assert "rkmmp_session_expirations_total 1" in rendered
    assert 'rkmmp_account_state_changes_total{action="create"} 1' in rendered
    assert all(marker not in rendered for marker in (A_MARKER, B_MARKER, actor.issuer, "internal-fixture"))


def test_synthetic_assertion_rejects_mixed_scope(subjects):
    _, alpha, beta, _ = subjects
    a = RagWorkspace(alpha)
    b = RagWorkspace(beta)
    scoped_document(a, A_MARKER)
    scoped_document(b, B_MARKER)

    def verify(documents):
        assert len(documents) == 1 and all(A_MARKER in item.text and B_MARKER not in item.text
                                           for item in documents)

    verify(a.documents())
    with pytest.raises(AssertionError):
        verify(a.documents() + b.documents())


def test_linked_result_cannot_serve_another_workspace(subjects, tmp_path):
    import os

    _, alpha, beta, _ = subjects
    paths = export_documents(dialogue(A_MARKER), alpha.directory() / "results")
    beta_folder = beta.directory() / "results" / "fixture-link"
    beta_folder.mkdir(parents=True)
    os.link(paths["json"], beta_folder / "transcript.json")
    with pytest.raises(Denied):
        AudioWorkspace(beta).read("fixture-link", "json")
    assert AudioWorkspace(beta).completed() == ()


def test_quarantine_copies_existing_version_history_once(subjects, tmp_path):
    registry, alpha, beta, _ = subjects
    source = Store(tmp_path / "source.sqlite")
    older, _ = source.put(load_document("original.txt", b"before edit"))
    current, _ = source.put(load_document("updated.txt", b"after edit", older.id),
                            replace_version=older.version)
    snapshot, count = snapshot_legacy(registry, source.path)
    assert count == 1 and assign(registry, snapshot, current.id, alpha.principal().id)
    assert RagWorkspace(alpha).versions(current.id) == (current, older)
    assert RagWorkspace(beta).versions(current.id) == ()


@pytest.mark.parametrize("role_first", [True, False])
def test_role_change_does_not_reverse_block(subjects, role_first):
    registry, alpha, _, admin = subjects
    key = alpha.principal().id
    actions = [{"role": "ADMIN"}, {"active": False}]
    for change in actions if role_first else reversed(actions):
        registry.update(admin.identity, key, **change)
    assert (key, "ADMIN", 0) in registry.users(admin.identity)
    with pytest.raises(Denied):
        alpha.principal()


def test_revoked_during_parsing_cannot_publish(subjects, monkeypatch):
    registry, alpha, _, admin = subjects
    workspace = RagWorkspace(alpha)
    key = alpha.principal().id

    def parse(*args):
        document = load_document(*args)
        registry.update(admin.identity, key, active=False)
        return document

    monkeypatch.setattr("src.workspaces.load_document", parse)
    with pytest.raises(Denied):
        workspace.put("one.txt", b"fixture")
    registry.update(admin.identity, key, active=True)
    assert not workspace.documents()


def test_reupload_after_replacement(subjects):
    workspace = RagWorkspace(subjects[1])
    first, _ = workspace.put("a.txt", b"first")
    updated, _ = workspace.put("b.txt", b"second", first.id, first.version)
    other, status = workspace.put("a.txt", b"first")
    assert status == "added" and other.id != first.id
    assert workspace.put("a.txt", b"first") == (other, "duplicate")
    workspace.delete(other.id, other.version)
    assert workspace.versions(first.id) == (updated, first)


def test_manual_export_size_limit_preserves_previous_version(subjects, monkeypatch):
    audio = AudioWorkspace(subjects[1])
    folder = audio._folder("results")
    original = export_documents(dialogue("fixture"), folder)["json"].parent.name
    monkeypatch.setattr("src.workspaces.MAX_SESSION_EXPORT", (folder / original / "transcript.json").stat().st_size)
    with pytest.raises(ValueError, match="delivery limit"):
        audio.save(original, dialogue("fixture" * 1000))
    assert [path.name for path in folder.iterdir()] == [original]


def test_rag_writer_rechecks_owner_after_preparing_payload(subjects, monkeypatch):
    registry, alpha, _, admin = subjects
    workspace = RagWorkspace(alpha)
    key = alpha.principal().id
    original = json.dumps
    changed = False

    def during_write(value, **kwargs):
        nonlocal changed
        if isinstance(value, dict) and "file_hash" in value and not changed:
            changed = True
            registry.update(admin.identity, key, active=False)
        return original(value, **kwargs)

    monkeypatch.setattr("src.rag.store.json.dumps", during_write)
    with pytest.raises(Denied):
        workspace.put("fixture.txt", b"fixture")
    assert changed
    registry.update(admin.identity, key, active=True)
    assert not workspace.documents()


@pytest.mark.parametrize("second, allowed", [
    ("missing", True), ("regular", True), ("zero", False),
    ("linked", False), ("symlink", False), ("reparse", False),
    ("permission", False),
])
def test_sqlite_journal_rechecks_transient_zero_links(tmp_path, monkeypatch, second, allowed):
    import stat
    from types import SimpleNamespace
    from src.access import private_sqlite

    db = tmp_path / "accounts.sqlite"
    journal = db.with_name(db.name + "-journal")
    initial = Path.lstat
    states = iter(["zero", second])

    def inspect(path):
        if path != journal:
            return initial(path)
        state = next(states)
        if state == "missing":
            raise FileNotFoundError
        if state == "permission":
            raise PermissionError
        return SimpleNamespace(
            st_mode=stat.S_IFLNK if state == "symlink" else stat.S_IFREG,
            st_nlink={"zero": 0, "linked": 2}.get(state, 1),
            st_file_attributes=0x400 if state == "reparse" else 0,
        )

    monkeypatch.setattr(Path, "lstat", inspect)
    if allowed:
        assert private_sqlite(db) == db
    else:
        with pytest.raises(PermissionError if second == "permission" else Denied):
            private_sqlite(db)
    assert list(states) == []


@pytest.mark.parametrize("suffix, links", [("", 0), ("-journal", 2), ("-wal", 2), ("-shm", 2)])
def test_sqlite_rejects_unsafe_entry_without_retry(tmp_path, monkeypatch, suffix, links):
    import stat
    from types import SimpleNamespace
    from src.access import private_sqlite

    db = tmp_path / "accounts.sqlite"
    initial = Path.lstat
    calls = []

    def inspect(path):
        if path.name != db.name + suffix:
            return initial(path)
        calls.append(path)
        return SimpleNamespace(st_mode=stat.S_IFREG, st_nlink=links)

    monkeypatch.setattr(Path, "lstat", inspect)
    with pytest.raises(Denied):
        private_sqlite(db)
    assert len(calls) == 1
