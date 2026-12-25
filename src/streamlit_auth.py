"""Streamlit boundary. Only Streamlit's validated OIDC claims can create an identity."""
from functools import lru_cache
import os
from pathlib import Path
import sqlite3

import streamlit as st
from streamlit import config as streamlit_config

from src.access import Access, Accounts, Denied, Identity, issuer_url
from src.observability import security_event


def app_mode():
    return os.environ.get("RKMMP_AUTH_MODE", "oidc")


def transport_safe():
    # Streamlit can otherwise emit content to a process-wide HTTP message cache.
    options = streamlit_config.get_option
    return (not options("server.enableStaticServing")
            and options("global.minCachedMessageSize") > options("server.maxMessageSize") * 1024**2)


@lru_cache(maxsize=1)
def oidc_transport_available():
    try:
        # Import the actual Streamlit transport. Authlib alone can be installed
        # while its optional Starlette HTTP transport is unavailable.
        from authlib.integrations.starlette_client import OAuth
        return callable(OAuth)
    except ImportError:
        return False


def oidc_configured():
    try:
        auth = st.secrets["auth"]
        return (oidc_transport_available()
                and all(isinstance(auth[k], str) and auth[k].strip()
                        for k in ("client_id", "client_secret", "cookie_secret"))
                and len(auth["cookie_secret"].strip()) >= 32
                and issuer_url(auth["server_metadata_url"])
                and issuer_url(auth["redirect_uri"])
                and auth["redirect_uri"].endswith("/oauth2callback")
                and not auth.get("expose_tokens")
                and not auth.get("client_kwargs"))
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return False


def session_identity(issuer):
    if not st.user.is_logged_in:
        return None
    return Identity.from_claims(st.user, issuer)


def _clear_session(stamp=None):
    if st.session_state.get("_access_scope") != stamp:
        st.session_state.clear()
        if stamp is not None:
            st.session_state["_access_scope"] = stamp


def _report_once(event, reason):
    if st.session_state.get("_access_event") != (event, reason):
        security_event(event, reason)
        st.session_state["_access_event"] = (event, reason)


def require_access(demo=None):
    if not transport_safe():
        _clear_session()
        st.error("Небезопасная конфигурация сервера. Доступ закрыт.")
        st.stop()
    mode = app_mode()
    if mode == "demo" and streamlit_config.get_option("server.address") in {"127.0.0.1", "::1"}:
        _clear_session(("demo",))
        if demo:
            demo()
        st.stop()
    identity = None
    message = "Вход не настроен. Обратитесь к оператору."
    configured = False
    try:
        issuer = os.environ.get("RKMMP_OIDC_ISSUER")
        root = os.environ.get("RKMMP_AUTH_ROOT")
        configured = mode == "oidc" and issuer_url(issuer) and root and oidc_configured()
        if configured and not st.session_state.get("_logout_pending"):
            identity = session_identity(issuer)
            if identity is not None:
                access = Access(Accounts(Path(root)), identity)
                principal = access.principal()
                _clear_session((identity.issuer, identity.subject, principal.id))
                if st.sidebar.button("Выйти", key="_oidc_logout"):
                    st.session_state.clear()
                    st.session_state["_logout_pending"] = True
                    try:
                        st.logout()
                    except Exception:
                        st.error("Сеанс приложения завершён. Закройте вкладку.")
                    st.stop()
                if principal.role == "ADMIN":
                    _admin(access)
                return access
            message = "Войдите, чтобы получить доступ к своим данным."
    except (Denied, sqlite3.Error, OSError, RuntimeError, TypeError, ValueError) as error:
        reason = error.reason if isinstance(error, Denied) else "storage"
        _clear_session(("denied", reason))
        if reason == "expired":
            _report_once("expiration", reason)
            message = "Срок входа истёк. Войдите снова."
        else:
            _report_once("authentication_failure", reason)
            message = "Доступ закрыт. Проверьте учётную запись или обратитесь к оператору."
        st.warning(message)
        if configured and st.button("Завершить сеанс", key="_oidc_end"):
            st.session_state.clear()
            st.session_state["_logout_pending"] = True
            try:
                st.logout()
            except Exception:
                st.error("Сеанс приложения завершён. Закройте вкладку.")
        st.stop()
    if st.session_state.get("_logout_pending"):
        st.warning("Сеанс завершён. Откройте приложение в новой вкладке для входа.")
        st.stop()
    _clear_session(("anonymous",))
    st.info(message)
    if configured and st.button("Войти", key="_oidc_login"):
        security_event("login")
        try:
            st.login()
        except Exception:
            security_event("authentication_failure", "provider")
            st.error("Вход временно недоступен. Обратитесь к оператору.")
    st.stop()


def _admin(access):
    registry = access.accounts
    try:
        with st.sidebar.expander("Управление пользователями"):
            issuer = access.identity.issuer
            subjects = registry.users(access.identity)
            by_id = {key: (role, bool(active)) for key, role, active in subjects}
            with st.form("_accounts_create", clear_on_submit=True):
                subject = st.text_input("OIDC subject", max_chars=255)
                role = st.selectbox("Роль новой учётной записи", ("USER", "ADMIN"))
                if st.form_submit_button("Добавить"):
                    registry.add(access.identity, issuer, subject, role)
                    st.rerun()
            with st.form("_accounts_change"):
                key = st.selectbox("Внутренний ID учётной записи", list(by_id))
                action = st.selectbox("Действие", ("Сменить роль на USER", "Сменить роль на ADMIN",
                                                   "Заблокировать", "Разблокировать"))
                if st.form_submit_button("Применить"):
                    role, active = by_id[key]
                    if action.startswith("Сменить"):
                        role = action.rsplit(" ", 1)[-1]
                    else:
                        active = action == "Разблокировать"
                    registry.update(access.identity, key, role=role, active=active)
                    st.rerun()
            if st.checkbox("Показать последние административные события", key="_audit"):
                columns = ("UTC", "Исполнитель", "Учётная запись", "Действие", "Результат", "Корреляция")
                st.dataframe([dict(zip(columns, row, strict=True))
                              for row in registry.recent_audit(access.identity)])
    except (Denied, sqlite3.Error, OSError, KeyError, ValueError):
        st.sidebar.error("Административная операция не выполнена.")
