"""Opt-in history in the owner's database, with atomic removal on source changes."""
from datetime import datetime, timezone
import json
import re
from uuid import uuid4


SENSITIVE = re.compile(
    r"(?i)(?:\b(?:authorization|bearer|password|passwd|cookie|credentials?|api[_ -]?key|"
    r"client[_ -]?secret|access[_ -]?token|refresh[_ -]?token)\b|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY|(?:sk-|hf_|gh[pousr]_|github_pat_)[a-z0-9_-]+|"
    r"[a-z0-9_-]{32,}|[a-z0-9_-]{12,}\.[a-z0-9_-]{12,}\.[a-z0-9_-]{12,})"
)


class History:
    def __init__(self, rag):
        self.rag = rag
        self.rag.access.principal()
        with rag.store._connection(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS local_history (
                id TEXT PRIMARY KEY, created TEXT NOT NULL, question TEXT NOT NULL,
                answer TEXT, method TEXT NOT NULL, sources TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS local_sources (
                entry TEXT NOT NULL, document TEXT NOT NULL, version TEXT NOT NULL,
                PRIMARY KEY (entry, document, version))""")
            db.execute("""CREATE TRIGGER IF NOT EXISTS local_history_cleanup
                AFTER DELETE ON local_history BEGIN
                    DELETE FROM local_sources WHERE entry=OLD.id;
                END""")
            # Store.put replaces a row using INSERT OR REPLACE. The insert trigger
            # covers this case even when recursive SQLite triggers are disabled.
            for event, record in (("DELETE", "OLD"), ("INSERT", "NEW"), ("UPDATE", "NEW")):
                db.execute(f"""CREATE TRIGGER IF NOT EXISTS local_history_{event}
                    AFTER {event} ON docs BEGIN
                    DELETE FROM local_history WHERE id IN (
                        SELECT entry FROM local_sources WHERE document={record}.id
                        AND NOT EXISTS (SELECT 1 FROM docs WHERE id=document AND file_hash=version));
                    END""")

    def record(self, question, method, snapshot, hits, answer):
        text = answer.text if answer else None
        if SENSITIVE.search(question) or (text and SENSITIVE.search(text)):
            return False
        # A model may use material it did not cite. Invalidate the entry for
        # any affected hit, including documents that are not in the answer.
        sources = tuple(hit.chunk for hit in hits)
        references = [{"document": c.document_id, "version": c.version, "chunk": c.id,
                       "start": c.start, "end": c.end} for c in sources]
        key = uuid4().hex
        with self.rag.store._connection(write=True) as db:
            self.rag.store._assert_snapshot(db, snapshot)
            db.execute("INSERT INTO local_history VALUES (?,?,?,?,?,?)",
                       (key, datetime.now(timezone.utc).isoformat(), question, text, method,
                        json.dumps(references)))
            db.executemany("INSERT INTO local_sources VALUES (?,?,?)",
                           [(key, doc, ver) for doc, ver in {(c.document_id, c.version) for c in sources}])
        return True

    def entries(self, offset=0):
        self.rag.access.principal()
        with self.rag.store._connection() as db:
            db.execute("BEGIN")
            total, = db.execute("SELECT COUNT(*) FROM local_history").fetchone()
            rows = db.execute("""SELECT id,created,question,answer,method,sources
                                 FROM local_history ORDER BY created DESC LIMIT 50 OFFSET ?""", (offset,))
            return total, [(key, date, question, answer, method, json.loads(sources))
                           for key, date, question, answer, method, sources in rows]

    def delete(self, key):
        with self.rag.store._connection(write=True) as db:
            return db.execute("DELETE FROM local_history WHERE id=?", (key,)).rowcount == 1

    def clear(self):
        with self.rag.store._connection(write=True) as db:
            db.execute("DELETE FROM local_history")
