"""Offline local administration. Run only from a trusted operator environment."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
from uuid import uuid4

from src.access import Accounts, Denied, ID, private_path, private_sqlite
from src.rag.store import SCHEMA_VERSION, Store


def snapshot_legacy(accounts, legacy):
    source = private_path(Path(legacy))
    if not source.is_file() or source.is_relative_to(accounts.root):
        raise ValueError("Invalid legacy source")
    for suffix in ("-wal", "-shm", "-journal"):
        private_path(source.with_name(source.name + suffix))
    quarantine = private_path(accounts.root / "quarantine")
    quarantine.mkdir(parents=True, mode=0o700, exist_ok=True)
    key = uuid4().hex
    target = quarantine / (key + ".sqlite")
    pending = target.with_suffix(".pending")
    try:
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as old, \
                closing(sqlite3.connect(pending)) as frozen:
            version, = old.execute("PRAGMA user_version").fetchone()
            if version not in (1, 2, SCHEMA_VERSION):
                raise ValueError("Unsupported legacy schema")
            old.backup(frozen)
            if frozen.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("Damaged legacy snapshot")
            count, = frozen.execute("SELECT COUNT(*) FROM docs").fetchone()
        pending.rename(target)
    finally:
        pending.unlink(missing_ok=True)
    return key, count


def quarantine_inventory(accounts, snapshot):
    with _frozen(accounts, snapshot) as source:
        return source.execute("SELECT id,file_hash FROM docs ORDER BY id").fetchall()


def _frozen(accounts, snapshot):
    if not ID.fullmatch(snapshot):
        raise ValueError("Invalid snapshot ID")
    frozen = private_path(accounts.root / "quarantine" / (snapshot + ".sqlite"))
    return closing(sqlite3.connect(frozen.as_uri() + "?mode=ro", uri=True))


def assign(accounts, snapshot, document_id, owner):
    """Reserve ownership centrally, then copy current and retained versions in one transaction."""
    if not ID.fullmatch(owner):
        raise ValueError("Invalid owner ID")
    with _frozen(accounts, snapshot) as source:
        record = source.execute("SELECT id,file_hash,payload FROM docs WHERE id=?", (document_id,)).fetchone()
        if record is None:
            raise ValueError("Unknown legacy document")
        previous = source.execute(
            "SELECT document_id,version,payload FROM document_versions WHERE document_id=?", (document_id,)
        ).fetchall() if source.execute("PRAGMA user_version").fetchone()[0] in (2, SCHEMA_VERSION) else []
    # Validate deserialization before adding any copied document to a workspace.
    active = Store._unpack(record[2])
    if (active.id, active.version) != record[:2]:
        raise ValueError("Invalid legacy document")
    for key, version, payload in previous:
        historical = Store._unpack(payload)
        if (historical.id, historical.version) != (key, version):
            raise ValueError("Invalid legacy version")

    with accounts.connection(write=True) as db:
        if not db.execute("SELECT 1 FROM users WHERE id=? AND active=1", (owner,)).fetchone():
            raise ValueError("Unknown or inactive owner")
        db.execute("""CREATE TABLE IF NOT EXISTS legacy_owners(
            document_id TEXT PRIMARY KEY, owner TEXT NOT NULL, snapshot TEXT NOT NULL,
            state TEXT NOT NULL CHECK(state IN ('pending','assigned')),
            FOREIGN KEY(owner) REFERENCES users(id))""")
        reserved = db.execute("SELECT owner,snapshot,state FROM legacy_owners WHERE document_id=?", (document_id,)).fetchone()
        if reserved and reserved[:2] != (owner, snapshot):
            raise Denied()
        if reserved and reserved[2] == "assigned":
            return False
        db.execute("INSERT OR IGNORE INTO legacy_owners VALUES (?,?,?,'pending')", (document_id, owner, snapshot))

    target = private_path(accounts.root / "users" / owner / "rag.sqlite")

    store = Store(target, guard=private_sqlite)
    with store._connection(write=True, document_change=True) as db:
        db.execute("CREATE TABLE IF NOT EXISTS legacy_receipts (document_id TEXT PRIMARY KEY, snapshot TEXT NOT NULL)")
        done = db.execute("SELECT snapshot FROM legacy_receipts WHERE document_id=?", (document_id,)).fetchone()
        if done is None:
            db.execute("INSERT INTO docs VALUES (?,?,?)", record)
            db.executemany("INSERT INTO document_versions VALUES (?,?,?)", previous)
            db.execute("DELETE FROM dense")
            db.execute("INSERT INTO legacy_receipts VALUES (?,?)", (document_id, snapshot))
        elif done != (snapshot,):
            raise ValueError("The pending assignment refers to another snapshot")
    with accounts.connection(write=True) as db:
        if db.execute("""UPDATE legacy_owners SET state='assigned'
                         WHERE document_id=? AND owner=? AND state='pending'""", (document_id, owner)).rowcount:
            accounts._audit(db, None, owner, "assign_legacy")
    return done is None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    bootstrap = commands.add_parser("bootstrap-admin")
    bootstrap.add_argument("--issuer", required=True)
    bootstrap.add_argument("--subject", required=True)
    stage = commands.add_parser("snapshot-legacy")
    stage.add_argument("--source", type=Path, required=True)
    inventory = commands.add_parser("quarantine-inventory")
    inventory.add_argument("snapshot")
    claim = commands.add_parser("assign-legacy")
    claim.add_argument("snapshot")
    claim.add_argument("document")
    claim.add_argument("owner")
    args = parser.parse_args()
    try:
        accounts = Accounts(args.root, initialize=args.command == "bootstrap-admin")
        if args.command == "bootstrap-admin":
            print(accounts.bootstrap(args.issuer, args.subject))
        elif args.command == "snapshot-legacy":
            key, count = snapshot_legacy(accounts, args.source)
            print(f"{key} — documents quarantined: {count}")
        elif args.command == "quarantine-inventory":
            for key, version in quarantine_inventory(accounts, args.snapshot):
                print(key, version)
        else:
            print("Assigned" if assign(accounts, args.snapshot, args.document, args.owner)
                  else "Already assigned")
    except (OSError, sqlite3.Error, ValueError):
        parser.exit(1, "Local administrative operation rejected. Check inputs and storage.\n")


if __name__ == "__main__":
    main()
