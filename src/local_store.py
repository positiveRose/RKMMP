"""Local-only profile, persistent drafts and links to owner-checked audio."""
from dataclasses import asdict, dataclass
from contextlib import closing, contextmanager
from threading import RLock
import json
from hashlib import sha256
import sqlite3
from time import time

from src.access import Access, Accounts, Denied, ID, Identity, private_path, private_sqlite
from src.audio_checkpoint import checksum, write_atomic
from src.audio_processor import MEDIA_TIMELINE_REVISION
from src.local_history import History
from src.rag.store import IndexChanged
from src.workspaces import AudioWorkspace, RagWorkspace

ISSUER = "https://local.rkmmp.invalid"
MODELS = ("tiny", "base", "small", "medium", "large-v3", "turbo")
METHODS = ("BM25", "Dense", "Hybrid")
PROVIDERS = ("Поиск без генерации", "Локальная модель", "DeepSeek")


class TimelineMismatch(ValueError):
    """The stored video transcript cannot be synchronized with its original timeline."""


@dataclass(frozen=True)
class Preferences:
    model: str = "small"
    device: str = "auto"
    method: str = "BM25"
    k: int = 5
    provider: str = PROVIDERS[0]
    port: int = 8080
    history: bool = False

    def __post_init__(self):
        if (type(self.history) is not bool or self.model not in MODELS or self.device not in ("auto", "cpu", "cuda")
                or self.method not in METHODS or self.provider not in PROVIDERS
                or type(self.k) is not int or not 1 <= self.k <= 10
                or type(self.port) is not int or not 1 <= self.port <= 65535):
            raise ValueError("Недопустимые настройки")


class LocalStore:
    def __init__(self, root, subject):
        self.root = root
        accounts = Accounts(root / "accounts", initialize=True)
        with accounts.connection(write=True) as db:
            users = db.execute("SELECT issuer,subject,role,active FROM users").fetchall()
            if not users:
                accounts._insert(db, ISSUER, subject, "USER")
            elif users != [(ISSUER, subject, "USER", 1)]:
                raise Denied("configuration")
        self.subject = subject
        self.lock = RLock()
        self._version_cache = {}
        self.access = Access(accounts, Identity(ISSUER, subject, time(), time() + 86400))
        self.audio = AudioWorkspace(self.access)
        self.audio.queue.initialize()
        self.rag = RagWorkspace(self.access)
        self.history = History(self.rag)
        self.settings = private_path(root / "preferences.json")
        self.drafts = private_sqlite(root / "drafts.sqlite")
        with self._draft_db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS drafts (ref TEXT PRIMARY KEY, rev INTEGER, data TEXT)")

    def renew(self):
        with self.lock:
            if self.access.identity.expires - time() < 3600:
                identity = Identity(ISSUER, self.subject, time(), time() + 86400)
                self.access = Access(self.access.accounts, identity)
                self.audio.access = self.rag.access = self.access
            self.access.principal()

    @contextmanager
    def _draft_db(self):
        self.access.principal()
        with closing(sqlite3.connect(private_sqlite(self.drafts))) as db, db:
            yield db

    def preferences(self):
        self.access.principal()
        if not self.settings.exists():
            return Preferences()
        return Preferences(**json.loads(private_path(self.settings).read_text("utf8")))

    def save_preferences(self, prefs):
        self.access.principal()
        with self.lock:
            write_atomic(private_path(self.settings), json.dumps(asdict(prefs)).encode())

    def draft(self, ref):
        with self._draft_db() as db:
            row = db.execute("SELECT rev,data FROM drafts WHERE ref=?", (ref,)).fetchone()
        return (row[0], json.loads(row[1])) if row else (0, {})

    def save_draft(self, ref, rev, changes):
        with self._draft_db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT rev FROM drafts WHERE ref=?", (ref,)).fetchone()
            if (row[0] if row else 0) != rev:
                raise ValueError("Черновик изменён в другой вкладке")
            db.execute("INSERT OR REPLACE INTO drafts VALUES (?,?,?)", (ref, rev + 1, json.dumps(changes)))
        return rev + 1

    def job(self, reference, dialogue):
        key = reference if ID.fullmatch(reference) else dialogue.metadata.get("local_recording")
        if not key:
            return None
        job = self.audio.queue.get(self.access.identity, key)
        if job.status != "completed" or job.source_name != dialogue.source:
            raise Denied()
        return job

    def recording(self, ref, dialogue):
        media = self.recording_info(ref, dialogue)
        if media is None:
            return None
        path, digest = media
        if checksum(path) != digest:
            raise ValueError("Запись повреждена")
        return path

    def prepared_checkpoint(self, job):
        with self.access.accounts.connection() as db:
            row = db.execute("SELECT generation,digest FROM audio_checkpoints WHERE job=? AND stage='prepare'",
                             (job.id,)).fetchone()
        if row is None:
            return None
        generation, digest = row
        folder = self.audio.queue.attempt_root(job, generation)
        raw = private_path(folder / "prepare.json").read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Запись повреждена")
        checkpoint = json.loads(raw)
        context = checkpoint["context"]
        if (context["owner"] != job.owner or context["input"] != job.digest or context["job"] != job.id
                or context["settings"] != job.settings or checkpoint["stage"] != "prepare"):
            raise ValueError("Запись повреждена")
        if job.suffix in (".mp4", ".mkv") and context.get("media_timeline_revision") != MEDIA_TIMELINE_REVISION:
            raise TimelineMismatch("Не подтверждена временная шкала видео")
        return folder, checkpoint

    def recording_info(self, ref, dialogue):
        job = self.job(ref, dialogue)
        if job is None:
            return None
        source = self.audio.queue.input_file(job)
        if not source.is_file():
            return None
        if source.stat().st_size > self.audio.queue.limits.upload_mib * 1024**2:
            raise ValueError("Запись повреждена")
        if source.suffix in (".mp4", ".mkv"):
            prepared = self.prepared_checkpoint(job)
            if prepared is None:
                raise TimelineMismatch("Не подтверждена временная шкала видео")
            if source.suffix == ".mp4":
                return source, job.digest
            if checksum(source) != job.digest:
                raise ValueError("Запись повреждена")
            # Browsers may not decode Matroska. Use the verified PCM checkpoint.
            folder, checkpoint = prepared
            pcm = private_path(folder / "prepared.wav")
            value = checkpoint["value"]
            if dialogue.metadata.get("enhancement"):
                pcm = private_path(folder / "original.wav")
                digest = value["original_digest"]
            else:
                digest = value["digest"]
            if pcm.stat().st_size > job.duration_limit * 32000 + 4096:
                raise ValueError("Запись повреждена")
            return pcm, digest
        return source, job.digest

    def publish(self, ref, dialogue, rev):
        from src.local_editor import materialize

        source = self.audio.result(ref)
        job = self.job(ref, source)
        self.audio.queue.check_storage()
        with self._draft_db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT rev,data FROM drafts WHERE ref=?", (ref,)).fetchone()
            if row is None or row[0] != rev:
                raise ValueError("Черновик изменён в другой вкладке")
            # A matching revision alone cannot prove that the caller used the same text.
            expected = materialize(source, json.loads(row[1]))
            if job:
                expected.metadata["local_recording"] = job.id
                dialogue.metadata["local_recording"] = job.id
            if dialogue.to_dict() != expected.to_dict():
                raise ValueError("Содержимое версии не совпадает с сохранённым черновиком")
            # A completed file rename can survive a failed SQLite commit.
            # A retry of the same draft must reuse the export rather than publish it twice.
            identifier = sha256(json.dumps([ref, rev, dialogue.to_dict()], sort_keys=True,
                                          allow_nan=False).encode()).hexdigest()[:32]
            saved = self.audio.save(ref, dialogue, revision_id=identifier)
            # A cleared draft keeps its revision so stale clients cannot reuse it.
            db.execute("UPDATE drafts SET rev=rev+1,data='{}' WHERE ref=?", (ref,))
            return saved

    def index(self, ref, *, expected_snapshot=None, expected_archive=None):
        from src.rag.documents import MAX_FILE, digest
        raw = self.audio.read(ref, "json")
        if len(raw) > MAX_FILE:
            raise ValueError("Для индексации нужен JSON до 8 МиБ")
        job = self.job(ref, self.audio.result(ref))
        if job is None:
            raise ValueError("Нет исходной записи")
        self.audio.queue.check_storage(len(raw))
        docs, archive = self.rag.document_view()
        if expected_archive is not None and archive != expected_archive:
            raise IndexChanged()
        snapshot = self.rag.store.snapshot(docs)
        if expected_snapshot is not None and snapshot != expected_snapshot:
            raise IndexChanged()
        target = next((d for d in docs if d.metadata.get("recording") == job.id), None)
        duplicate = next((d for d in docs if d.file_hash == digest(raw)), None)
        if duplicate and not target:
            target = duplicate
        return self.rag.put("transcript.json", raw, target.id if target else None,
                            target.version if target else None, recording=(job.id, ref),
                            expected_snapshot=snapshot, expected_archive=archive)

    def source(self, doc):
        ref = doc.metadata.get("transcript")
        if not ref:
            return None
        from src.rag.documents import digest
        if digest(self.audio.read(ref, "json")) != doc.version:
            raise Denied()
        job = self.job(ref, self.audio.result(ref))
        if not job or job.id != doc.metadata.get("recording"):
            raise Denied()
        return ref
