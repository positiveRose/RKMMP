from pathlib import Path
import asyncio
import json
import os

import pytest

from src.access import Accounts, Denied
from src.document_export import export_documents
from src.local_profile import create_profile
from src.local_session import COOKIE, HOST, ORIGIN, LocalSession
from src.local_store import LocalStore, Preferences
from src.models import AlignedSegment, Dialogue
from src.rag.search import SearchFilter


@pytest.fixture
def local(tmp_path, monkeypatch):
    from src.storage_space import DEFAULT_RESERVE, Requirement
    monkeypatch.setattr("src.audio_jobs.temporary_storage", lambda: Requirement(tmp_path, DEFAULT_RESERVE))
    return LocalStore(*create_profile(tmp_path))


def test_profile_is_independent_and_reopens(local, tmp_path):
    owner = local.access.principal()
    assert owner.role == "USER"
    local.save_preferences(Preferences(k=7))
    local.rag.put("Тест.txt", "Текст".encode())
    reopened = LocalStore(*create_profile(tmp_path))
    assert reopened.access.principal() == owner
    assert reopened.preferences().k == 7
    assert len(reopened.rag.documents()) == 1
    with pytest.raises(Denied):
        LocalStore(local.root, "a" * 32)
    with pytest.raises(Denied):
        Accounts(tmp_path / "outside", initialize=True).principal(local.access.identity)


def test_refuse_foreign_directory(tmp_path):
    foreign = tmp_path / "RKMMP-Local"
    foreign.mkdir()
    with pytest.raises(Denied):
        create_profile(tmp_path)
    assert not list(foreign.iterdir())


def test_profile_renewal(local, monkeypatch):
    monkeypatch.setattr("src.local_store.time", lambda: local.access.identity.expires + 1)
    owner = local.access.principal()
    original = local.access.identity
    local.renew()
    assert local.access.identity.expires > original.expires
    assert local.audio.access.principal() == local.rag.access.principal() == owner


def test_single_use_and_expiry(monkeypatch):
    now = [1000]
    monkeypatch.setattr("src.local_session.monotonic", lambda: now[0])
    gate = LocalSession(None)
    ticket = gate.issue().split("#")[-1].encode()
    assert gate.redeem(b"invalid") is None
    token = gate.redeem(ticket)
    assert gate.valid(token) and gate.redeem(ticket) is None
    second = gate.issue().split("#")[-1].encode()
    now[0] += 91
    assert gate.redeem(second) is None
    now[0] += 43200
    assert not gate.valid(token)


@pytest.mark.parametrize("port", [8510, 18510])
def test_asgi_denies_untrusted_clients(port):
    seen = []

    async def app(scope, receive, send):
        seen.append(scope["path"])

    gate = LocalSession(app, port=port)
    assert gate.issue().startswith(f"http://127.0.0.1:{port}/_local/start#")
    token = gate.redeem(gate.issue().split("#")[-1].encode())

    def request(kind, path, *, host=gate.host, origin=gate.origin, cookie=None):
        headers = [(b"host", host.encode()), (b"origin", origin.encode())]
        if cookie:
            headers.append((b"cookie", f"{COOKIE}={cookie}".encode()))
        scope = dict(type=kind, method="GET", path=path, headers=headers, client=("127.0.0.1", 1))
        sent = []

        async def send(value):
            sent.append(value)

        asyncio.run(gate(scope, None, send))
        return sent

    other = "127.0.0.1:18510" if port == 8510 else HOST
    assert request("http", "/media/file.wav", cookie=token, host=other)[0]["status"] == 403
    assert request("http", "/media/file.wav")[0]["status"] == 403
    assert request("websocket", "/_stcore/stream")[0]["code"] == 1008
    assert request("http", "/media/file.wav", cookie=token, host="localhost:8510")[0]["status"] == 403
    assert request("websocket", "/_stcore/stream", cookie=token, origin="http://127.0.0.1:8080")[0]["code"] == 1008
    assert seen == []
    request("websocket", "/_stcore/stream", cookie=token)
    assert seen == ["/_stcore/stream"]


def test_local_ignores_environment_and_dotenv(tmp_path):
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    code = ("import os,run_local;run_local.isolate();import config;"
            "assert not config.settings_env and 'DEEPSEEK_API_KEY' not in os.environ "
            "and 'HF_TOKEN' not in os.environ and 'RKMMP_AUTH_ROOT' not in os.environ "
            "and os.environ['RKMMP_AUTH_MODE']=='local'")
    env = dict(os.environ, DEEPSEEK_API_KEY="synthetic", HF_TOKEN="synthetic",
               RKMMP_AUTH_ROOT="untrusted", RKMMP_AUTH_MODE="oidc")
    subprocess.run([sys.executable, "-B", "-c", code], cwd=root, env=env, check=True)


def test_draft_conflict_and_revisions(local):
    from src.local_editor import materialize

    dialogue = Dialogue("пример.wav", "ru", 2, "test", {"A": "A"}, [AlignedSegment(0, 1, "A", "Исходный")])
    ref = export_documents(dialogue, local.access.directory() / "results")["json"].parent.name
    rev = local.save_draft(ref, 0, {"0": {"text": "Исправлено"}})
    with pytest.raises(ValueError):
        local.save_draft(ref, 0, {})
    with pytest.raises(ValueError, match="не совпадает"):
        local.publish(ref, dialogue, rev)
    assert local.draft(ref) == (rev, {"0": {"text": "Исправлено"}})
    assert local.audio.result_count() == 1
    saved = local.publish(ref, materialize(dialogue, local.draft(ref)[1]), rev)
    assert local.audio.result(saved).source == dialogue.source
    assert local.audio.result(saved).segments[0].text == "Исправлено"
    assert local.draft(ref) == (rev + 1, {})
    local.save_draft(ref, rev + 1, {"0": {"text": "Ещё одна правка"}})
    with pytest.raises(ValueError):
        local.publish(ref, dialogue, rev)
    assert local.draft(ref)[1]["0"]["text"] == "Ещё одна правка"


def test_restricted_search_preserves_offsets(local):
    dialogue = Dialogue("пример.wav", "ru", 6, "test", {"A": "А", "B": "Б"},
                        [AlignedSegment(0, 2, "A", "Договор подписан"),
                         AlignedSegment(3, 5, "B", "Договор отменён")])
    doc, _ = local.rag.put("пример.json", json.dumps(dialogue.to_dict()).encode())
    for filt in (SearchFilter(doc.id, speaker="A"), SearchFilter(interval=(0, 2))):
        _, hits = local.rag.search("договор", "BM25", 5, filt, scoped=True)
        assert len(hits) == 1
        chunk = hits[0].chunk
        assert chunk.text == doc.text[chunk.start:chunk.end] == "Договор подписан"
        assert chunk.blocks[0].speaker == "A" and chunk.blocks[0].start_seconds == 0


def test_scoped_search_keeps_one_copy_of_overlapping_utterance(local):
    rows = [AlignedSegment(i, i + 1, "A", "маркер" if i == 55 else "слово") for i in range(70)]
    dialogue = Dialogue("пример.wav", "ru", 70, "test", {"A": "А"}, rows)
    doc, _ = local.rag.put("пример.json", json.dumps(dialogue.to_dict()).encode())
    for filt in (SearchFilter(doc.id, speaker="A"), SearchFilter(interval=(55, 56))):
        _, hits = local.rag.search("маркер", "BM25", 5, filt, scoped=True)
        assert [hit.chunk.text for hit in hits] == ["маркер"]
        assert hits[0].chunk.blocks[0].start_seconds == 55


def test_key_callback_cannot_fall_back_to_environment(monkeypatch):
    from src.rag.deepseek import DeepSeek, DeepSeekError
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic")
    client = DeepSeek(None, key_provider=lambda: None)
    with pytest.raises(DeepSeekError) as err:
        client.complete(("system", "question"), 10, str, "scope")
    assert err.value.code == "missing_key"


def test_history_is_private_and_invalidated_with_source(local, tmp_path):
    doc, _ = local.rag.put("Тест.txt", "Соглашение подписано".encode())
    snapshot, hits = local.rag.search("соглашение", "BM25", 5, SearchFilter())
    assert local.history.record("Соглашение?", "BM25", snapshot, hits, None)
    assert not local.history.record("Authorization: synthetic", "BM25", snapshot, hits, None)
    assert LocalStore(*create_profile(tmp_path)).history.entries()[0] == 1
    assert LocalStore(*create_profile(tmp_path / "other")).history.entries()[0] == 0
    key, _, question, _, _, sources = local.history.entries()[1][0]
    assert question == "Соглашение?" and sources[0]["version"] == doc.version
    assert "подписано" not in json.dumps(sources, ensure_ascii=False)
    assert local.history.delete(key)
    assert local.history.entries()[0] == 0
    local.history.record(question, "BM25", snapshot, hits, None)
    new, _ = local.rag.put("Другое.txt", "Соглашение отменено".encode(), doc.id, doc.version)
    assert local.history.entries()[0] == 0
    with pytest.raises(ValueError):
        local.history.record(question, "BM25", snapshot, hits, None)
    snapshot, hits = local.rag.search("соглашение", "BM25", 5, SearchFilter())
    assert local.history.record(question, "BM25", snapshot, hits, None)
    assert local.rag.delete(new.id, new.version)
    assert local.history.entries()[0] == 0


def test_storage_and_history_clear(local):
    from src.local_diagnostics import storage
    local.rag.put("Тест.txt", "Переговоры".encode())
    snapshot, hits = local.rag.search("переговоры", "BM25", 5, SearchFilter())
    local.history.record("Переговоры", "BM25", snapshot, hits, None)
    local.history.clear()
    assert local.history.entries()[0] == 0
    size, volumes = storage(local)
    assert size["Документы и версии"] > 0 and size["Векторные индексы"] == 0
    assert volumes and all(free > 0 for _, free in volumes)


def test_history_drops_answer_if_uncited_source_changes(local):
    from src.rag.answers import Answer

    first, _ = local.rag.put("первый.txt", "Решение принято".encode())
    second, _ = local.rag.put("второй.txt", "Решение изменено".encode())
    snapshot, hits = local.rag.search("решение", "BM25", 5, SearchFilter())
    cited = next(hit.chunk for hit in hits if hit.chunk.document_id == first.id)
    answer = Answer("answered", "Решение принято [S1]", (cited,))
    assert local.history.record("Решение?", "BM25", snapshot, hits, answer)
    assert local.history.entries()[1][0][3] == answer.text
    local.rag.delete(second.id, second.version)
    assert local.history.entries()[0] == 0


def test_stale_question_cannot_trigger_generation(local):
    from src.ui_search import search

    doc, _ = local.rag.put("первый.txt", "Запись теста".encode())
    snapshot = local.rag.snapshot()
    local.rag.put("второй.txt", "Запись теста два".encode(), doc.id, doc.version)

    def external(*args, **kwargs):
        pytest.fail("A stale search must not reach a provider")

    with pytest.raises(Denied):
        search(local.rag, "Запись", "BM25", 5, (None, None, None, None, None), False, None,
               True, "deepseek", 8080, True, external=external, expected_snapshot=snapshot)


def test_diagnostics_stays_separate_from_private_configuration(local, monkeypatch):
    from src.local_diagnostics import packages, storage
    from src.child_environment import child_environment

    monkeypatch.setenv("RKMMP_AUTH_MODE", "local")
    monkeypatch.setenv("RKMMP_CHILD_ROLE", "local")
    assert packages()["streamlit"]
    size, _ = storage(local)
    assert not size["Исходные записи"]
    for component in ("worker", "diarization", "transcription", "inference", "ffmpeg", "grafana"):
        env = child_environment(component)
        assert not any(name in env for name in ("DEEPSEEK_API_KEY", "RKMMP_DEEPSEEK_LEDGER"))


def test_local_direct_reload_requires_cookie():
    gate = LocalSession(None)

    def call(path, cookie="", body=b"", origin=ORIGIN):
        messages = []
        scope = {"type": "http", "method": "POST" if body else "GET", "path": path,
                 "client": ("127.0.0.1", 55000), "headers": [
                     (b"host", HOST.encode()), (b"origin", origin.encode()),
                     (b"cookie", cookie.encode()), (b"content-length", str(len(body)).encode()),
                     (b"content-type", b"text/plain")]}

        async def receive():
            return {"type": "http.request", "body": body}

        async def send(message):
            messages.append(message)

        asyncio.run(gate(scope, receive, send))
        return messages[0]["status"], dict(messages[0]["headers"])

    path = "/_local/recording/" + "a" * 32
    assert call(path)[0] == 403
    assert call("/transcripts")[0] == 403
    ticket = gate.issue().split("#")[-1].encode()
    status, headers = call("/_local/login", body=ticket)
    assert status == 204 and b"HttpOnly" in headers[b"set-cookie"]
    cookie = headers[b"set-cookie"].decode().split(";")[0]
    assert call(path, cookie)[0] == 404
    assert call("/_local/recording/..", cookie)[0] == 404
    assert call(path, cookie, origin="http://127.0.0.1:8080")[0] == 403
    assert call("/transcripts", cookie)[1][b"location"] == b"/?page=transcripts"
    assert call("/transcripts", cookie, origin="http://127.0.0.1:8080")[0] == 403


def test_nvml_sampling_preserves_device_index_and_releases_library():
    from unittest.mock import Mock
    from src.local_nvml import sample

    api = Mock()
    api.nvmlInit_v2.return_value = api.nvmlDeviceGetCount_v2.return_value = 0
    api.nvmlDeviceGetCount_v2.side_effect = lambda value: setattr(value._obj, "value", 2) or 0
    api.nvmlDeviceGetHandleByIndex_v2.side_effect = [1, 0]
    api.nvmlDeviceGetUtilizationRates.side_effect = lambda _, value: setattr(value._obj, "gpu", 35) or 0

    def memory(_, value):
        value._obj.used, value._obj.total = 1024**2, 4 * 1024**2
        return 0

    api.nvmlDeviceGetMemoryInfo.side_effect = memory
    assert sample(api) == [(1, 35, 1, 4)]
    api.nvmlShutdown.assert_called_once_with()
    api.nvmlInit_v2.return_value = 1
    assert sample(api) == []
    api.nvmlShutdown.assert_called_once_with()


@pytest.mark.parametrize("body", [b'{"default_generation_settings":null}', b'[' * 1200 + b']' * 1200])
def test_bad_local_response_does_not_hide_hits(local, monkeypatch, body):
    from io import BytesIO
    from src.ui_search import search

    local.rag.put("Тест.txt", "Решение принято".encode())
    monkeypatch.setattr("src.rag.answers.build_opener",
                        lambda *args: type("Opener", (), {"open": lambda *a, **kw: BytesIO(body)})())
    _, hits, answer, _, error = search(local.rag, "Решение", "BM25", 5, (None,) * 5, False, None,
                                       True, "local", 8080, True)
    assert hits and answer is None and error


@pytest.mark.parametrize("revoke", ["/props", "/apply-template", "/tokenize"])
def test_local_generation_checks_snapshot_before_each_request(local, monkeypatch, revoke):
    from io import BytesIO
    from src.ui_search import search

    doc, _ = local.rag.put("Тест.txt", "Решение принято".encode())
    calls = []

    def request(self, req, timeout):
        route = req.selector
        calls.append(route)
        if route == revoke:
            local.rag.delete(doc.id, doc.version)
        result = {"/props": {"total_slots": 1, "default_generation_settings": {"n_ctx": 4096}},
                  "/apply-template": {"prompt": "текст<think></think>"},
                  "/tokenize": {"tokens": [1, 2]}}
        return BytesIO(json.dumps(result[route]).encode())

    monkeypatch.setattr("src.rag.answers.build_opener", lambda *args: type("Opener", (), {"open": request})())
    with pytest.raises(Denied):
        search(local.rag, "Решение", "BM25", 5, (None,) * 5, False, None, True, "local", 8080, True)
    assert calls[-1] == revoke


def test_search_question_unicode_limit(local):
    from src.ui_search import search

    def lookup(query):
        return search(local.rag, query, "BM25", 5, (None,) * 5, False, None, False, "local", 8080, True)

    assert not lookup("Я" * 2000)[1]
    with pytest.raises(ValueError):
        lookup("Я" * 2001)


def test_local_documents_cannot_add_on_retry_after_stale_update(local):
    from streamlit.testing.v1 import AppTest

    first, _ = local.rag.put("plan.txt", b"first revision")
    app = AppTest.from_string("""
import streamlit as st
from types import SimpleNamespace
from src.local_ui import Site
store = st.session_state.store
ui = SimpleNamespace(state=st.session_state, rag=store.rag, audio=store.audio,
                     document_labels=Site.document_labels, source=store.source)
Site.documents(ui)
""")
    app.session_state.store = local
    app.run()
    assert not app.exception
    app.selectbox[0].set_value(first.id)
    app.file_uploader[0].upload("plan.txt", b"old tab replacement", "text/plain")
    app.run()
    assert not app.exception
    updated, _ = local.rag.put("plan.txt", b"second revision", first.id, first.version)
    next(b for b in app.button if b.label == "Индексировать").click().run()
    assert not app.exception
    assert local.rag.documents() == (updated,)
    assert app.warning
    next(b for b in app.button if b.label == "Индексировать").click().run()
    assert not app.exception
    assert local.rag.documents() == (updated,)
    next(b for b in app.button if b.label == "Подтвердить список документов").click().run()
    assert local.rag.documents() == (updated,)
    app.selectbox[0].set_value(updated.id)
    next(b for b in app.button if b.label == "Индексировать").click().run()
    assert not app.exception
    revised, = local.rag.documents()
    assert revised.id == updated.id and revised.text == "old tab replacement"
    assert not app.warning
    app.checkbox[-1].check().run()
    next(b for b in app.button if b.label == "Подтвердить удаление").click().run()
    assert not app.exception and not app.warning
    assert not local.rag.documents()


def test_local_bad_external_config_does_not_disable_search(local, monkeypatch):
    from types import SimpleNamespace
    from src.local_ui import Site

    def reject(path):
        raise Denied("configuration")

    monkeypatch.setattr("src.local_ui.private_path", reject)
    monkeypatch.setattr("src.local_ui.installed_models", lambda: (False, False, False, False))
    site = Site(SimpleNamespace(store=local))
    assert not site.external and site.rag is local.rag


def test_local_form_requires_new_consent(local, monkeypatch):
    from streamlit.testing.v1 import AppTest

    local.rag.put("plan.txt", b"schedule confirmed")
    calls = []

    def external(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("synthetic transport unavailable")

    monkeypatch.setenv("RKMMP_RAG_E5", "")
    monkeypatch.setattr("src.local_ui.local_generator", external)
    monkeypatch.setattr("src.local_ui.installed_models", lambda: (False, False, False, False))
    app = AppTest.from_string("""
import streamlit as st
from types import SimpleNamespace
from src.local_ui import Site
site = Site(SimpleNamespace(store=st.session_state.store))
site.external = True
site.questions()
""")
    app.session_state.store = local
    app.run()

    def submit(allow):
        next(w for w in app.selectbox if w.label == "Генерация").set_value("DeepSeek")
        next(w for w in app.text_input if w.label == "Вопрос").set_value("schedule")
        if allow:
            next(w for w in app.checkbox if w.label.startswith("Разрешаю")).check()
        next(w for w in app.button if w.label == "Найти").click().run()
        assert not app.exception

    submit(False)
    assert not calls
    submit(True)
    assert len(calls) == 1
    assert not next(w for w in app.checkbox if w.label.startswith("Разрешаю")).value
    submit(False)
    assert len(calls) == 1


def test_local_policy_revocation_stops_retry(tmp_path, monkeypatch):
    from io import BytesIO
    from urllib.error import HTTPError
    from src.local_ui import local_generator
    from src.rag.deepseek import URL

    key = tmp_path / "deepseek.key"
    key.write_text("synthetic-local-test", encoding="ascii")
    key.chmod(0o600)
    policy = tmp_path / "deepseek-policy.json"
    policy.write_text('{"max_attempts":2,"max_usd":1,"input_usd_per_million":1,"output_usd_per_million":2}',
                      encoding="ascii")
    policy.chmod(0o600)
    client = local_generator(tmp_path, "test", authorize=lambda: None).backend
    observed = []

    def refuse(request, timeout):
        observed.append(True)
        policy.unlink()
        raise HTTPError(URL, 429, "", {}, BytesIO())

    monkeypatch.setattr("src.rag.deepseek.sleep", lambda _: None)
    monkeypatch.setattr(client.client.opener, "open", refuse)
    with pytest.raises((OSError, ValueError, RuntimeError)):
        client.client.complete(("system", "question"), 64, json.loads, "test", authorize=client.authorize)
    assert len(observed) == 1
    assert not client.client.ledger.pending()
    key.write_text("x" * 4097, encoding="ascii")
    with pytest.raises(ValueError):
        client.client.key_provider()


def test_local_stale_delete_preserves_new_archive(local):
    from streamlit.testing.v1 import AppTest

    first, _ = local.rag.put("plan.txt", b"first revision")
    app = AppTest.from_string("""
import streamlit as st
from types import SimpleNamespace
from src.local_ui import Site
store = st.session_state.store
ui = SimpleNamespace(state=st.session_state, rag=store.rag, audio=store.audio,
                     document_labels=Site.document_labels, source=store.source)
Site.documents(ui)
""")
    app.session_state.store = local
    app.run()
    assert not app.exception
    app.checkbox[-1].check().run()
    updated, _ = local.rag.put("plan.txt", b"second revision", first.id, first.version)
    local.rag.put("plan.txt", b"first revision", first.id, updated.version)
    next(b for b in app.button if b.label == "Подтвердить удаление").click().run()
    assert not app.exception
    assert local.rag.versions(first.id) == (first, updated)
    assert app.warning


@pytest.mark.parametrize("revoke", ["/apply-template", "/completion"])
def test_local_generation_rejects_revoked_access_without_document_changes(local, monkeypatch, revoke):
    from io import BytesIO
    from src.ui_search import search

    local.rag.put("Тест.txt", "Решение принято".encode())
    revoked = False
    calls = []
    principal = local.rag.access.accounts.principal

    def verify(identity):
        if revoked:
            raise Denied()
        return principal(identity)

    def request(self, req, timeout):
        nonlocal revoked
        calls.append(req.selector)
        revoked = req.selector == revoke
        responses = {
            "/props": {"total_slots": 1, "default_generation_settings": {"n_ctx": 4096}},
            "/apply-template": {"prompt": "текст<think></think>"},
            "/tokenize": {"tokens": [1, 2]},
            "/completion": {"truncated": False, "tokens_evaluated": 2, "tokens_predicted": 20,
                            "stop_type": "eos", "content": '{"status":"answered","answer":"Да [S1].","source_ids":["S1"]}'},
        }
        return BytesIO(json.dumps(responses[req.selector]).encode())

    monkeypatch.setattr(local.rag.access.accounts, "principal", verify)
    monkeypatch.setattr("src.rag.answers.build_opener", lambda *args: type("Opener", (), {"open": request})())
    with pytest.raises(Denied):
        search(local.rag, "Решение", "BM25", 5, (None,) * 5, False, None, True, "local", 8080, True)
    assert calls[-1] == revoke


@pytest.mark.parametrize("damage", [None, "txt", "docx", "docx.sha256", "legacy", "large", "missing_json", "oversize_json"])
def test_publish_failure_retains_draft_and_retry_does_not_duplicate(local, monkeypatch, damage):
    from contextlib import contextmanager
    import sqlite3

    dialogue = Dialogue("пример.wav", "ru", 2, "test", {"A": "A"}, [AlignedSegment(0, 1, "A", "Исходный")])
    ref = export_documents(dialogue, local.access.directory() / "results")["json"].parent.name
    draft = {"0": {"text": "Исправлено"}}
    rev = local.save_draft(ref, 0, draft)
    from src.local_editor import materialize
    dialogue = materialize(dialogue, draft)
    db = local._draft_db

    @contextmanager
    def fail_commit():
        with db() as connection:
            yield connection
            raise sqlite3.OperationalError("disk is full")

    with monkeypatch.context() as patch:
        patch.setattr(local, "_draft_db", fail_commit)
        with pytest.raises(sqlite3.OperationalError):
            local.publish(ref, dialogue, rev)
    assert local.draft(ref) == (rev, draft)
    result = next(name for name in local.audio.completed() if name != ref)
    if damage == "legacy":
        # Reproduce the original layout, including the unversioned folder name.
        folder = local.access.directory() / "results" / result
        result = result.replace("_v2-", "_")
        folder.rename(folder.with_name(result))
        (local.access.directory() / "results" / result / "transcript.docx.sha256").unlink()
        (local.access.directory() / "results" / result / "transcript.sha256.json").unlink()
    elif damage == "large":
        # Model a tight import limit without allocating multi-megabyte fixtures.
        monkeypatch.setattr("src.rag.documents.MAX_EXPANDED", 1)
    elif damage in ("missing_json", "oversize_json"):
        target = local.access.directory() / "results" / result / "transcript.json"
        if damage == "missing_json":
            target.unlink()
        else:
            with target.open("r+b") as stream:
                stream.truncate(24 * 1024**2 + 1)
        with pytest.raises(ValueError):
            local.publish(ref, dialogue, rev)
        assert local.draft(ref) == (rev, draft)
        assert len(list(target.parent.parent.iterdir())) == 2
        return
    elif damage:
        (local.access.directory() / "results" / result / ("transcript." + damage)).write_bytes(b"truncated")
        with pytest.raises(ValueError):
            local.publish(ref, dialogue, rev)
        assert local.draft(ref) == (rev, draft)
        assert local.audio.result_count() == 2
        return
    saved = local.publish(ref, dialogue, rev)
    assert local.audio.result(saved).segments[0].text == "Исправлено"
    assert local.draft(ref) == (rev + 1, {})
    assert local.audio.result_count() == 2


def test_publish_failure_before_export_preserves_original(local, monkeypatch):
    from src.local_editor import materialize

    dialogue = Dialogue("пример.wav", "ru", 2, "test", {"A": "A"}, [AlignedSegment(0, 1, "A", "Исходный")])
    ref = export_documents(dialogue, local.access.directory() / "results")["json"].parent.name
    draft = {"0": {"text": "Исправлено"}}
    rev = local.save_draft(ref, 0, draft)

    def fail(*args, **kwargs):
        raise OSError("disk is full")

    monkeypatch.setattr("docx.document.Document.save", fail)
    with pytest.raises(OSError):
        local.publish(ref, materialize(dialogue, draft), rev)
    assert local.draft(ref) == (rev, draft)
    assert local.audio.result_count() == 1
    assert local.audio.result(ref).segments[0].text == "Исходный"

def test_missing_default_browser_allows_retry(monkeypatch, capsys):
    from types import SimpleNamespace
    from src.local_runtime import Services

    gate = LocalSession(None)
    service = SimpleNamespace(session=gate)
    calls = []

    def launch(url, new):
        calls.append(url)
        if len(calls) == 1:
            raise OSError("Unavailable")
        return True

    monkeypatch.setattr("src.local_runtime.webbrowser.open", launch)
    Services.open_browser(service)
    message = capsys.readouterr().out
    assert "Enter" in message and gate.ticket not in message
    Services.open_browser(service)
    assert len(calls) == 2 and calls[0] != calls[1]
    assert gate.redeem(calls[0].split("#")[1].encode()) is None
    assert gate.redeem(calls[1].split("#")[1].encode())

def test_missing_ffmpeg_disables_preview(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("src.local_ui.ffmpeg_path", lambda: "absent-ffmpeg.exe")
    app = AppTest.from_string("""
from types import SimpleNamespace
import streamlit as st
from src.local_ui import Site
from src.local_session import LocalSession
ui = SimpleNamespace(state=st.session_state, services=SimpleNamespace(session=LocalSession(None)),
                     audio=SimpleNamespace(queue=SimpleNamespace(limits=SimpleNamespace(duration=3600))))
Site.sound_options(ui, SimpleNamespace(file_id="synthetic", name="a.wav"))
""")
    app.run()
    assert not app.exception
    assert any("FFmpeg не найден" in w.value for w in app.warning)
    assert next(b for b in app.button if b.label == "Прослушать фрагмент").disabled
