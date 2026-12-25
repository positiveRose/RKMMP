from time import time

import pytest

from src.access import Access, Accounts, Identity


@pytest.fixture
def ui_auth(tmp_path, monkeypatch):
    from src import streamlit_auth

    issuer = "https://issuer.example.invalid"
    registry = Accounts(tmp_path / "private", initialize=True)

    def identity(subject):
        now = time()
        return Identity.from_claims({"iss": issuer, "sub": subject, "iat": now - 1, "exp": now + 600}, issuer)

    registry.bootstrap(issuer, "operator")
    registry.add(identity("operator"), issuer, "alpha", "USER")
    registry.add(identity("operator"), issuer, "beta", "USER")
    current = {"identity": identity("alpha")}
    monkeypatch.setenv("RKMMP_AUTH_MODE", "oidc")
    monkeypatch.setenv("RKMMP_AUTH_ROOT", str(registry.root))
    monkeypatch.setenv("RKMMP_OIDC_ISSUER", issuer)
    monkeypatch.setattr(streamlit_auth, "oidc_configured", lambda: True)
    monkeypatch.setattr(streamlit_auth, "session_identity", lambda _: current["identity"])
    return registry, identity, current


@pytest.fixture
def ui_access(ui_auth):
    registry, _, current = ui_auth
    return Access(registry, current["identity"])


@pytest.fixture
def ui_rag_db(ui_access):
    return ui_access.directory() / "rag.sqlite"
