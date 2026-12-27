from time import time

import pytest

from src.access import Access, Accounts, Identity


@pytest.fixture
def powershell_probe():
    """Run a bounded Windows integration check without forwarding the host environment."""
    import os
    from base64 import b64encode
    import subprocess

    from src.child_environment import child_environment, powershell

    def run(script, *, cwd, **variables):
        env = child_environment("acl")
        # Respect a process-scoped signed-script policy in the test shell.
        if os.environ.get("PSExecutionPolicyPreference") in {"AllSigned", "RemoteSigned", "Restricted"}:
            env["PSExecutionPolicyPreference"] = os.environ["PSExecutionPolicyPreference"]
        env.update(variables)
        encoded = b64encode(script.encode("utf-16-le")).decode("ascii")
        try:
            return subprocess.run(
                [powershell(), "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                cwd=cwd, env=env, capture_output=True, timeout=60)
        except subprocess.TimeoutExpired:
            pytest.fail("Windows PowerShell integration check exceeded 60 seconds", pytrace=False)

    return run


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
