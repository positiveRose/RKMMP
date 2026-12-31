"""Local account registry and server-side authorization for the Streamlit applications."""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
import os
from pathlib import Path
import re
import sqlite3
import stat
from time import time
from urllib.parse import urlsplit
from uuid import uuid4

from src.observability import security_event

ROLES = ("USER", "ADMIN")
ID = re.compile(r"[0-9a-f]{32}", re.ASCII)


class Denied(PermissionError):
    def __init__(self, reason="forbidden"):
        super().__init__("Access denied")
        self.reason = reason


def forbid(reason="forbidden"):
    security_event("denied", reason)
    raise Denied(reason)


def issuer_url(value):
    try:
        parts = urlsplit(value)
        return bool(parts.scheme == "https" and parts.hostname and not (
            parts.username or parts.password or parts.query or parts.fragment))
    except (AttributeError, TypeError, ValueError):
        return False


@dataclass(frozen=True)
class Identity:
    issuer: str
    subject: str
    issued: float
    expires: float

    @classmethod
    def from_claims(cls, claims, issuer):
        try:
            subject, issued, expires = (claims[key] for key in ("sub", "iat", "exp"))
            if (not issuer_url(issuer) or claims["iss"] != issuer
                    or type(subject) is not str or not subject.strip() or len(subject) > 255
                    or any(ord(char) < 33 or ord(char) > 126 for char in subject)
                    or type(issued) not in (int, float) or type(expires) not in (int, float)
                    or not isfinite(issued) or not isfinite(expires) or expires <= issued
                    or issued > time() + 60):
                raise ValueError
        except (KeyError, OverflowError, TypeError, ValueError):
            raise Denied("invalid_identity") from None
        return cls(issuer, subject, issued, expires)


@dataclass(frozen=True)
class Principal:
    id: str
    role: str


def _private_entry(item, *, sqlite_sidecar=False):
    if ":" in item.name:
        raise Denied("storage")
    for attempt in range(2):
        try:
            entry = item.lstat()
        except FileNotFoundError:
            return
        if stat.S_ISLNK(entry.st_mode) or getattr(entry, "st_file_attributes", 0) & 0x400:
            raise Denied("storage")
        if not stat.S_ISREG(entry.st_mode) or entry.st_nlink == 1:
            return
        # Windows can report zero links while SQLite removes a journal.
        # Recheck the entire entry once, including any replacement.
        if not sqlite_sidecar or entry.st_nlink != 0 or attempt:
            raise Denied("storage")


def private_path(path):
    """Reject symlinks, Windows reparse points and hard-linked files along a private path."""
    path = Path(path)
    if not path.is_absolute() or ".." in path.parts or path.anchor.startswith("\\\\"):
        raise Denied("storage")
    for item in (*reversed(path.parents), path):
        if item == Path(item.anchor):
            continue
        _private_entry(item)
    return path


def private_sqlite(path):
    """Check the parent chain once and check each SQLite file and sidecar."""
    private_path(path.parent)
    for suffix in ("", "-journal", "-wal", "-shm"):
        _private_entry(path.with_name(path.name + suffix), sqlite_sidecar=bool(suffix))
    return path


def private_root(value):
    root = private_path(value)
    repo = Path(__file__).resolve().parents[1]
    if root == Path(root.anchor) or root.is_relative_to(repo) or repo.is_relative_to(root):
        raise Denied("configuration")
    return root


class Accounts:
    def __init__(self, root, *, initialize=False):
        self.root = private_root(root)
        self.path = self.root / "accounts.sqlite"
        if initialize:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            with self.connection(write=True, create=True) as db:
                ver = db.execute("PRAGMA user_version").fetchone()[0]
                if ver not in (0, 1):
                    raise Denied("storage")
                db.execute("""CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY, issuer TEXT NOT NULL, subject TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('USER','ADMIN')),
                    active INTEGER NOT NULL CHECK(active IN (0,1)),
                    UNIQUE(issuer,subject))""")
                db.execute("CREATE INDEX IF NOT EXISTS active_admins ON users(role) WHERE active=1")
                db.execute("""CREATE TABLE IF NOT EXISTS audit (
                    seq INTEGER PRIMARY KEY, occurred TEXT NOT NULL, actor TEXT,
                    target TEXT, action TEXT NOT NULL, outcome TEXT NOT NULL, correlation TEXT NOT NULL)""")
                db.execute("PRAGMA user_version=1")

    @contextmanager
    def connection(self, write=False, create=False):
        private_sqlite(self.path)
        mode = "rwc" if create else "rw" if write else "ro"
        db = sqlite3.connect(self.path.as_uri() + "?mode=" + mode, uri=True, timeout=5)
        try:
            if write:
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("BEGIN IMMEDIATE")
            if not create and db.execute("PRAGMA user_version").fetchone() != (1,):
                raise Denied("storage")
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _principal(db, identity, admin=False):
        if identity is None:
            forbid("anonymous")
        if identity.expires <= time():
            forbid("expired")
        row = db.execute("SELECT id,role,active FROM users WHERE issuer=? AND subject=?",
                         (identity.issuer, identity.subject)).fetchone()
        if row is None:
            forbid("unknown")
        key, role, active = row
        if not active:
            forbid("disabled")
        if not ID.fullmatch(key) or role not in ROLES:
            forbid("storage")
        if admin and role != "ADMIN":
            forbid("role")
        return Principal(key, role)

    def principal(self, identity):
        with self.connection() as db:
            return self._principal(db, identity)

    @staticmethod
    def _insert(db, issuer, subject, role):
        if role not in ROLES:
            raise ValueError("Invalid role")
        current = time()
        Identity.from_claims({"iss": issuer, "sub": subject, "iat": current, "exp": current + 1}, issuer)
        key = uuid4().hex
        db.execute("INSERT INTO users VALUES (?,?,?,?,1)", (key, issuer, subject, role))
        return key

    @staticmethod
    def _audit(db, actor, target, action):
        db.execute("INSERT INTO audit (occurred,actor,target,action,outcome,correlation) VALUES (?,?,?,?,?,?)",
                   (datetime.now(timezone.utc).isoformat(), actor, target, action, "success", uuid4().hex))

    def bootstrap(self, issuer, subject):
        """Operator-only CLI operation. Never called by a login flow."""
        with self.connection(write=True) as db:
            if db.execute("SELECT 1 FROM users LIMIT 1").fetchone():
                forbid("bootstrap")
            key = self._insert(db, issuer, subject, "ADMIN")
            self._audit(db, None, key, "bootstrap")
        security_event("account", "bootstrap")
        return key

    def add(self, actor, issuer, subject, role):
        with self.connection(write=True) as db:
            principal = self._principal(db, actor, admin=True)
            key = self._insert(db, issuer, subject, role)
            self._audit(db, principal.id, key, "create")
        security_event("account", "create")
        return key

    def update(self, actor, target, *, role=None, active=None):
        if ((role is None and active is None) or (role is not None and role not in ROLES)
                or (active is not None and type(active) is not bool)):
            raise ValueError("Invalid account state")
        with self.connection(write=True) as db:
            principal = self._principal(db, actor, admin=True)
            previous = db.execute("SELECT role,active FROM users WHERE id=?", (target,)).fetchone()
            if previous is None:
                forbid("unknown")
            # Resolve omitted fields under the same writer lock as revocation.
            role = previous[0] if role is None else role
            active = bool(previous[1]) if active is None else active
            if (role, int(active)) == previous:
                return False
            if (previous == ("ADMIN", 1) and not (role == "ADMIN" and active)
                    and db.execute("SELECT count(*) FROM users WHERE role='ADMIN' AND active=1").fetchone() == (1,)):
                forbid("last_admin")
            db.execute("UPDATE users SET role=?,active=? WHERE id=?", (role, active, target))
            if not active and db.execute("SELECT 1 FROM sqlite_master WHERE name='audio_jobs'").fetchone():
                count=db.execute("""UPDATE audio_jobs SET cancel_requested=1 WHERE owner=?
                              AND cancel_requested=0 AND status IN ('queued','running','retry_wait')""",
                                 (target,)).rowcount
                if count:
                    db.execute("""INSERT INTO audio_events VALUES ('owner_revoked',?)
                                  ON CONFLICT(event) DO UPDATE SET count=count+excluded.count""",(count,))
            self._audit(db, principal.id, target, "update")
        security_event("account", "update")
        return True

    def users(self, actor):
        with self.connection() as db:
            self._principal(db, actor, admin=True)
            return db.execute("SELECT id,role,active FROM users ORDER BY id").fetchall()

    def recent_audit(self, actor):
        with self.connection() as db:
            self._principal(db, actor, admin=True)
            return db.execute("""SELECT occurred,actor,target,action,outcome,correlation
                                 FROM audit ORDER BY seq DESC LIMIT 50""").fetchall()


@dataclass(frozen=True)
class Access:
    accounts: Accounts
    identity: Identity

    def principal(self):
        return self.accounts.principal(self.identity)

    def directory(self):
        principal = self.principal()
        return private_path(self.accounts.root / "users" / principal.id)
