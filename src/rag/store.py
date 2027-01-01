"""SQLite stores a complete document version and publishes dense vectors atomically."""
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from src.rag.documents import Block, Document, digest, safe_name
from src.rag.search import Dense, checked_vectors

SCHEMA_VERSION = 3


class IndexChanged(ValueError):
    """The displayed index no longer describes the record being updated."""


class Store:
    def __init__(self, path, *, guard=None, authorize_write=nullcontext):
        self._authorize_write = authorize_write
        self.path = Path(path)
        self._guard = guard
        if self._guard:
            self._guard(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Requests reopening an initialized store do not need a writer lock.
        with self._connection() as db:
            if db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION:
                return
        with self._connection(write=True) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1, 2, SCHEMA_VERSION):
                raise ValueError("Несовместимая версия хранилища")
            db.execute("CREATE TABLE IF NOT EXISTS docs (id TEXT PRIMARY KEY, "
                       "file_hash TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS dense (key TEXT PRIMARY KEY, "
                       "metadata TEXT NOT NULL, vectors BLOB NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS passages ("
                       "space TEXT NOT NULL, chunk_id TEXT NOT NULL, document_id TEXT NOT NULL, "
                       "version TEXT NOT NULL, vector BLOB NOT NULL, "
                       "PRIMARY KEY (space, chunk_id))")
            db.execute("""CREATE TABLE IF NOT EXISTS document_versions (
                document_id TEXT NOT NULL, version TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (document_id, version))""")
            db.execute("CREATE TABLE IF NOT EXISTS document_revision (id INTEGER PRIMARY KEY CHECK(id=1), "
                       "revision INTEGER NOT NULL)")
            db.execute("INSERT OR IGNORE INTO document_revision VALUES (1, 0)")
            db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    @contextmanager
    def _connection(self, write=False, *, document_change=False):
        if self._guard:
            self._guard(self.path)
        db = sqlite3.connect(self.path, timeout=15)
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
                # A reader must not hold up the account writer lock through a long commit.
                if self._authorize_write is not nullcontext:
                    db.execute("PRAGMA busy_timeout=1000")
            yield db
            if document_change:
                db.execute("UPDATE document_revision SET revision=revision+1 WHERE id=1")
            if write:
                # Prepare changes under the RAG lock, then authorize immediately
                # before commit. Revocation and publication are serialized.
                with self._authorize_write():
                    db.commit()
        finally:
            db.close()

    @staticmethod
    def _unpack(payload):
        data = json.loads(payload)
        data["blocks"] = tuple(Block(**{**block, "overlapping_speakers":
                                         tuple(block["overlapping_speakers"])})
                               for block in data["blocks"])
        data["aliases"] = tuple(data["aliases"])
        return Document(**data)

    def documents(self):
        with self._connection() as db:
            return tuple(self._unpack(row[0]) for row in
                         db.execute("SELECT payload FROM docs ORDER BY id"))

    def document_view(self):
        """Read the displayed documents and their revision from one SQLite snapshot."""
        with self._connection() as db:
            db.execute("BEGIN")
            revision = self._archive_snapshot(db)
            docs = tuple(self._unpack(row[0]) for row in db.execute("SELECT payload FROM docs ORDER BY id"))
            return docs, revision

    def put(self, document, *, replace_version=None, expected_snapshot=None, expected_archive=None):
        with self._connection(write=True, document_change=True) as db:
            self._assert_archive(db, expected_archive)
            if expected_snapshot is not None:
                self._assert_snapshot(db, expected_snapshot)
            # Attaching a recording to an imported JSON changes its metadata
            # without changing the (id, file_hash) snapshot.
            link = document.metadata.get("recording")
            if link:
                for (payload,) in db.execute("SELECT payload FROM docs WHERE id != ?", (document.id,)):
                    if json.loads(payload)["metadata"].get("recording") == link:
                        raise IndexChanged("Запись уже связана с другим документом")
            duplicate = db.execute("SELECT payload FROM docs WHERE file_hash=?",
                                   (document.file_hash,)).fetchone()
            if duplicate:
                existing = self._unpack(duplicate[0])
                if replace_version is not None and existing.id != document.id:
                    raise ValueError("Эти байты уже принадлежат другому документу")
                if link:
                    prior_link = existing.metadata.get("recording")
                    if prior_link and prior_link != link:
                        raise ValueError("Несовместимый источник записи")
                    if existing.blocks != document.blocks or existing.text != document.text:
                        raise ValueError("Этот файл уже импортирован в другом формате")
                    existing = replace(existing, metadata=document.metadata)
                    db.execute("UPDATE docs SET payload=? WHERE id=?",
                               (json.dumps(asdict(existing), ensure_ascii=False), existing.id))
                return existing, "duplicate"
            prior = db.execute("SELECT file_hash,payload FROM docs WHERE id=?", (document.id,)).fetchone()
            if prior and replace_version is None and document.id == document.file_hash:
                # The original bytes can be imported again after a replacement.
                document = replace(document, id=uuid4().hex)
                prior = None
            if (prior[0] if prior else None) != replace_version:
                raise ValueError("Версия изменилась. Обновите список документов.")
            if prior:
                db.execute("INSERT OR REPLACE INTO document_versions VALUES (?,?,?)",
                           (document.id, *prior))
            db.execute("INSERT OR REPLACE INTO docs VALUES (?, ?, ?)",
                       (document.id, document.file_hash,
                        json.dumps(asdict(document), ensure_ascii=False, allow_nan=False)))
            db.execute("DELETE FROM dense")
            db.execute("DELETE FROM passages WHERE document_id=?", (document.id,))
        return document, "updated" if prior else "added"

    def confirm_export_alias(self, document_id, filename):
        """Only call after provenance was matched explicitly by the operator."""
        with self._connection(write=True, document_change=True) as db:
            row = db.execute("SELECT payload FROM docs WHERE id=?", (document_id,)).fetchone()
            if row is None:
                raise ValueError("Документ отсутствует")
            document = self._unpack(row[0])
            updated = replace(document, aliases=tuple(dict.fromkeys((*document.aliases, safe_name(filename)))))
            db.execute("UPDATE docs SET payload=? WHERE id=?",
                       (json.dumps(asdict(updated), ensure_ascii=False), document_id))

    @staticmethod
    def _archive_snapshot(db):
        # A document write can change the archive or metadata without changing file_hash.
        return db.execute("SELECT revision FROM document_revision WHERE id=1").fetchone()[0]

    def _assert_archive(self, db, expected):
        if expected is not None and self._archive_snapshot(db) != expected:
            raise IndexChanged("Документы или их версии изменились")

    def archive_snapshot(self):
        with self._connection() as db:
            return self._archive_snapshot(db)

    def delete(self, document_id, version, *, expected_archive=None):
        with self._connection(write=True, document_change=True) as db:
            self._assert_archive(db, expected_archive)
            removed = db.execute("DELETE FROM docs WHERE id=? AND file_hash=?",
                                 (document_id, version)).rowcount
            if removed:
                db.execute("DELETE FROM document_versions WHERE document_id=?", (document_id,))
                db.execute("DELETE FROM dense")
                db.execute("DELETE FROM passages WHERE document_id=?", (document_id,))
            return bool(removed)

    def versions(self, document_id):
        """Return retained versions only while a current document exists."""
        with self._connection() as db:
            row = db.execute("SELECT payload FROM docs WHERE id=?", (document_id,)).fetchone()
            if row is None:
                return ()
            active = self._unpack(row[0])
            archived = db.execute(
                "SELECT payload FROM document_versions WHERE document_id=? AND version<>? ORDER BY version",
                (document_id, active.version),
            ).fetchall()
            return (active, *(self._unpack(item[0]) for item in archived))

    def current_snapshot(self):
        with self._connection() as db:
            return db.execute("SELECT id,file_hash FROM docs ORDER BY id").fetchall()

    @staticmethod
    def snapshot(documents):
        return sorted((doc.id, doc.version) for doc in documents)

    def dense_index(self, documents, chunks, provider, rebuild=False):
        import numpy as np

        chunks = tuple(chunks)
        snapshot = self.snapshot(documents)
        if len({c.id for c in chunks}) != len(chunks):
            raise ValueError("Повторяющийся ID чанка")
        source_versions = set(snapshot)
        if any((c.document_id, c.version) not in source_versions for c in chunks):
            raise ValueError("Чанк принадлежит другой версии документа")
        configs = sorted({json.dumps(asdict(c.config), sort_keys=True) for c in chunks})
        manifest = dict(schema=1, model=provider.model_id, revision=provider.revision,
                        dimension=provider.dimension, chunks=[chunk.id for chunk in chunks],
                        configs=[json.loads(config) for config in configs],
                        documents=snapshot)
        space = json.dumps([provider.model_id, provider.revision, provider.dimension])
        encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
        key = digest(encoded.encode())
        with self._connection() as db:
            db.execute("BEGIN")
            self._assert_snapshot(db, snapshot)
            row = db.execute("SELECT metadata,vectors FROM dense WHERE key=?", (key,)).fetchone()
            cached_ids = set() if not row or rebuild else {
                item[0] for item in db.execute(
                    "SELECT chunk_id FROM passages WHERE space=?", (space,))
            }
            cached = {} if rebuild or row else {
                chunk_id: (document_id, version, blob)
                for chunk_id, document_id, version, blob in db.execute(
                    "SELECT chunk_id,document_id,version,vector FROM passages WHERE space=?", (space,))
            }
        if row and not rebuild:
            if row[0] != encoded or len(row[1]) != len(chunks) * provider.dimension * 4:
                raise ValueError("Повреждён векторный индекс")
            matrix = np.frombuffer(row[1], dtype="<f4").reshape(len(chunks), provider.dimension)
            dense = Dense(chunks, provider, matrix)
            missing_cache = [i for i, chunk in enumerate(chunks) if chunk.id not in cached_ids]
            if missing_cache:
                with self._connection(write=True) as db:
                    self._assert_snapshot(db, snapshot)
                    db.executemany("INSERT OR IGNORE INTO passages VALUES (?,?,?,?,?)", (
                        (space, chunks[i].id, chunks[i].document_id, chunks[i].version,
                         row[1][i * provider.dimension * 4:(i + 1) * provider.dimension * 4])
                        for i in missing_cache
                    ))
            return dense
        matrix = np.empty((len(chunks), provider.dimension), dtype=np.float32)
        missing = []
        for i, chunk in enumerate(chunks):
            entry = cached.get(chunk.id)
            if entry is None:
                missing.append(i)
                continue
            document_id, version, blob = entry
            if ((document_id, version) != (chunk.document_id, chunk.version)
                    or len(blob) != provider.dimension * 4):
                raise ValueError("Повреждён вектор чанка")
            matrix[i] = np.frombuffer(blob, dtype="<f4")
        if missing:
            vectors = provider.encode([chunks[i].text for i in missing], "passage")
            matrix[missing] = checked_vectors(vectors, len(missing), provider.dimension)
        matrix = checked_vectors(matrix, len(chunks), provider.dimension)
        with self._connection(write=True) as db:
            self._assert_snapshot(db, snapshot)
            db.execute("INSERT OR REPLACE INTO dense VALUES (?,?,?)",
                       (key, encoded, matrix.astype("<f4", copy=False).tobytes()))
            db.executemany("INSERT OR REPLACE INTO passages VALUES (?,?,?,?,?)", (
                (space, chunks[i].id, chunks[i].document_id, chunks[i].version,
                 matrix[i].astype("<f4", copy=False).tobytes()) for i in missing
            ))
        return Dense(chunks, provider, matrix)

    @staticmethod
    def _assert_snapshot(db, snapshot):
        rows = db.execute("SELECT id,file_hash FROM docs ORDER BY id").fetchall()
        if rows != snapshot:
            raise IndexChanged("Документы изменились во время индексации")
