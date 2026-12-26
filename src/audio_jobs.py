"""Durable audio admission, owner authorization and fenced transitions in SQLite."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from time import time
from uuid import uuid4

from src.access import ID, Denied, forbid, private_path
from src.audio_processor import SUPPORTED
from src.rag.documents import safe_name

ACTIVE = ("queued", "running", "retry_wait")
STAGES = ("prepare", "diarization", "transcription", "alignment", "export")
ERRORS = frozenset(("input", "timeout", "worker", "config", "io", "checkpoint", "permission", "internal"))
SCHEMA = 1


class JobRejected(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


class LeaseLost(RuntimeError):
    pass


@dataclass(frozen=True)
class Limits:
    upload_mib: int = 64
    duration: int = 3600
    pending: int = 24
    per_owner: int = 4
    running: int = 1
    per_minute: int = 6
    reserve_mib: int = 2048
    attempts: int = 3
    lease: int = 30
    deadline: int = 7200
    stage_timeout: int = 3600

    def __post_init__(self):
        if (any(type(x) is not int or x < 1 for x in asdict(self).values())
                or self.lease < 3 or self.lease >= self.deadline or self.attempts > 3
                or self.stage_timeout > self.deadline or self.running > 8
                or self.duration > 14400 or self.upload_mib > 512):
            raise ValueError("Invalid audio queue limits")

    @classmethod
    def from_env(cls):
        return cls(**{name: int(os.environ["RKMMP_JOB_" + name.upper()])
                      for name in asdict(cls()) if "RKMMP_JOB_" + name.upper() in os.environ})

    @property
    def workspace_bytes(self):
        return (self.duration * 32000 + 64 * 1024**2) * self.attempts


@dataclass(frozen=True)
class Job:
    id: str
    owner: str
    status: str
    generation: int
    attempts: int
    max_attempts: int
    stage: str | None
    progress: int
    error: str | None
    settings: str
    source_name: str
    suffix: str
    digest: str
    duration_limit: int
    deadline: float | None
    result: str | None
    worker: str | None


_COLUMN_NAMES = ("id,owner,status,generation,attempts,max_attempts,stage,progress,error,"
                 "settings,source_name,suffix,digest,duration_limit,deadline,result,worker")
_TERMINAL = frozenset(("completed", "failed", "cancelled"))


class AudioQueue:
    def __init__(self, accounts, limits=None, clock=time):
        self.accounts = accounts
        self.limits = limits or Limits.from_env()
        self.clock = clock

    def initialize(self):
        with self.accounts.connection(write=True) as db:
            db.execute("CREATE TABLE IF NOT EXISTS audio_queue_schema (version INTEGER PRIMARY KEY)")
            db.execute("INSERT OR IGNORE INTO audio_queue_schema VALUES (?)", (SCHEMA,))
            self.check_schema(db)
            db.execute("""CREATE TABLE IF NOT EXISTS audio_jobs (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL REFERENCES users(id), request TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('queued','running','retry_wait','completed','failed','cancelled')),
                generation INTEGER NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL, manual_retries INTEGER NOT NULL DEFAULT 0,
                stage TEXT, progress INTEGER NOT NULL DEFAULT 0, error TEXT,
                settings TEXT NOT NULL, source_name TEXT NOT NULL, suffix TEXT NOT NULL, digest TEXT NOT NULL,
                duration_limit INTEGER NOT NULL, reserve INTEGER NOT NULL,
                created REAL NOT NULL, updated REAL NOT NULL, ready REAL NOT NULL,
                started REAL, done REAL, deadline REAL, lease REAL, heartbeat REAL, result TEXT, worker TEXT,
                cancel_requested INTEGER NOT NULL DEFAULT 0, UNIQUE(owner,request))""")
            db.execute("CREATE INDEX IF NOT EXISTS audio_owner_time ON audio_jobs(owner,created DESC)")
            db.execute("CREATE INDEX IF NOT EXISTS audio_ready ON audio_jobs(status,ready,created)")
            db.execute("CREATE INDEX IF NOT EXISTS audio_lease ON audio_jobs(status,lease)")
            db.execute("""CREATE TABLE IF NOT EXISTS audio_checkpoints (
                job TEXT NOT NULL REFERENCES audio_jobs(id), stage TEXT NOT NULL,
                generation INTEGER NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(job,stage))""")
            db.execute("""CREATE TABLE IF NOT EXISTS audio_workers (
                id TEXT PRIMARY KEY, seen REAL NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS audio_events (
                event TEXT PRIMARY KEY, count INTEGER NOT NULL DEFAULT 0)""")
            db.execute("""CREATE TABLE IF NOT EXISTS audio_latency (
                kind TEXT NOT NULL, bucket INTEGER NOT NULL, count INTEGER NOT NULL,
                total REAL NOT NULL, PRIMARY KEY(kind,bucket))""")

    @staticmethod
    def check_schema(db):
        if db.execute("SELECT version FROM audio_queue_schema").fetchall() != [(SCHEMA,)]:
            raise JobRejected("schema")

    def ready(self):
        with self.accounts.connection() as db:
            self.check_schema(db)
        return True

    def job_root(self, owner, key):
        if not (ID.fullmatch(owner) and ID.fullmatch(key)):
            forbid()
        return private_path(self.accounts.root / "users" / owner / "jobs" / key)

    def attempt_root(self, job, generation=None):
        value = job.generation if generation is None else generation
        if type(value) is not int or value < 1:
            raise ValueError("Invalid generation")
        return private_path(self.job_root(job.owner, job.id) / "attempts" / str(value))

    def input_file(self, job):
        if job.suffix not in SUPPORTED:
            raise ValueError("Invalid media extension")
        return private_path(self.job_root(job.owner, job.id) / ("source" + job.suffix))

    @staticmethod
    def _event(db, event, count=1):
        db.execute("""INSERT INTO audio_events VALUES (?,?) ON CONFLICT(event)
                   DO UPDATE SET count=count+excluded.count""", (event, count))

    @staticmethod
    def _duration(db, kind, seconds):
        from bisect import bisect_left
        bucket = bisect_left(QUEUE_BUCKETS, seconds)
        db.execute("""INSERT INTO audio_latency VALUES (?,?,1,?)
                      ON CONFLICT(kind,bucket) DO UPDATE SET count=count+1,total=total+excluded.total""",
                   (kind, bucket, seconds))

    def _capacity(self, db, owner, reserve):
        now = self.clock()
        waiting = db.execute("SELECT count(*) FROM audio_jobs WHERE status IN ('queued','retry_wait')").fetchone()[0]
        owned = db.execute("""SELECT count(*) FROM audio_jobs WHERE owner=?
                              AND status IN ('queued','running','retry_wait')""", (owner,)).fetchone()[0]
        recent = db.execute("SELECT count(*) FROM audio_jobs WHERE owner=? AND created>?",
                            (owner, now - 60)).fetchone()[0]
        if waiting >= self.limits.pending or owned >= self.limits.per_owner:
            raise JobRejected("queue_full")
        if recent >= self.limits.per_minute:
            raise JobRejected("rate_limit")
        reserved = db.execute("SELECT coalesce(sum(reserve),0) FROM audio_jobs WHERE status IN "
                              "('queued','running','retry_wait')").fetchone()[0]
        if self.disk_free() < self.limits.reserve_mib * 1024**2 + reserved + reserve:
            raise JobRejected("disk")

    def disk_free(self):
        if os.name == "nt" and Path("C:/").exists() and shutil.disk_usage("C:/").free < 5 * 1024**3:
            return 0
        return shutil.disk_usage(self.accounts.root).free

    def submit(self, identity, name, payload, settings, request=None, *, correlation_id=None):
        if not 0 < len(payload) <= self.limits.upload_mib * 1024**2:
            raise JobRejected("size")
        name = safe_name(name)
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED:
            raise JobRejected("type")
        if settings.device == "cuda" and os.getenv("RKMMP_AUDIO_CPU_ONLY") == "1":
            raise JobRejected("config")
        encoded = json.dumps(settings.to_dict(), sort_keys=True, ensure_ascii=False)
        digest = sha256(payload).hexdigest()
        request = request or sha256((digest + suffix + encoded).encode()).hexdigest()
        if not 1 <= len(request) <= 128:
            raise JobRejected("request")
        # Do not keep the accounts writer lock across a potentially slow upload.
        with self.accounts.connection() as db:
            self.check_schema(db)
            owner = self.accounts._principal(db, identity).id
            existing = self._existing(db, owner, request, digest, encoded, suffix)
            if existing:
                return existing
        reserved = self.limits.workspace_bytes
        if self.disk_free() < self.limits.reserve_mib * 1024**2 + len(payload) + reserved:
            with self.accounts.connection(write=True) as db:
                self._event(db, "rejected_disk")
            raise JobRejected("disk")
        job = correlation_id if isinstance(correlation_id, str) and ID.fullmatch(correlation_id) else uuid4().hex
        home = self.job_root(owner, job)
        home.mkdir(parents=True, mode=0o700, exist_ok=False)
        pending = home / "source.pending"
        source = home / ("source" + suffix)
        keep = False
        try:
            with pending.open("xb") as file:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
            pending.rename(source)
            sync_directory(home)
            rejection = None
            with self.accounts.connection(write=True) as db:
                self.check_schema(db)
                if self.accounts._principal(db, identity).id != owner:
                    forbid()
                existing = self._existing(db, owner, request, digest, encoded, suffix)
                if existing:
                    return existing
                try:
                    # Free space now already excludes the staged source bytes.
                    self._capacity(db, owner, reserved)
                except JobRejected as error:
                    rejection = error
                    self._event(db, "rejected_" + error.code)
                else:
                    now = self.clock()
                    db.execute("""INSERT INTO audio_jobs
                        (id,owner,request,status,max_attempts,settings,source_name,suffix,digest,
                         duration_limit,reserve,created,updated,ready)
                        VALUES (?,?,?,'queued',?,?,?,?,?,?,?,?,?,?)""",
                        (job,owner,request,self.limits.attempts,encoded,name,suffix,digest,
                         self.limits.duration,reserved,now,now,now))
                    self._event(db, "enqueued")
                    # An uncertain commit must never cause deletion of an accepted source.
                    keep = True
            if rejection:
                raise rejection
            return job
        finally:
            if not keep:
                pending.unlink(missing_ok=True)
                source.unlink(missing_ok=True)
                home.rmdir()

    @staticmethod
    def _existing(db, owner, request, digest, encoded, suffix):
        existing = db.execute("SELECT id,digest,settings,suffix FROM audio_jobs WHERE owner=? AND request=?",
                              (owner, request)).fetchone()
        if existing:
            if existing[1:] != (digest, encoded, suffix):
                raise JobRejected("request_conflict")
            return existing[0]
        return None

    def list(self, identity, limit=50, *, completed_only=False):
        with self.accounts.connection() as db:
            self.check_schema(db)
            owner = self.accounts._principal(db, identity).id
            clause = "AND status='completed'" if completed_only else ""
            return [Job(*row) for row in db.execute(
                f"SELECT {_COLUMN_NAMES} FROM audio_jobs WHERE owner=? {clause} ORDER BY created DESC LIMIT ?",
                (owner, min(200, max(1, limit))))]

    def get(self, identity, key):
        with self.accounts.connection() as db:
            self.check_schema(db)
            owner = self.accounts._principal(db, identity).id
            row = db.execute(f"SELECT {_COLUMN_NAMES} FROM audio_jobs WHERE owner=? AND id=?",
                             (owner, key)).fetchone()
            if row is None:
                forbid()
            return Job(*row)

    def cancel(self, identity, key):
        with self.accounts.connection(write=True) as db:
            owner = self.accounts._principal(db, identity).id
            row = db.execute("SELECT status FROM audio_jobs WHERE id=? AND owner=?", (key,owner)).fetchone()
            if not row:
                forbid()
            if row[0] == "running":
                db.execute("UPDATE audio_jobs SET cancel_requested=1 WHERE id=?", (key,))
            elif row[0] not in _TERMINAL:
                self._transition(db, key, "cancelled", "permission", self.clock())

    def retry(self, identity, key):
        with self.accounts.connection(write=True) as db:
            owner = self.accounts._principal(db, identity).id
            row = db.execute("SELECT status,manual_retries,reserve FROM audio_jobs WHERE owner=? AND id=?",
                             (owner,key)).fetchone()
            if not row:
                forbid()
            if row[:2] != ("failed",0):
                raise JobRejected("retry_unavailable")
            self._capacity(db, owner, row[2])
            now = self.clock()
            db.execute("""UPDATE audio_jobs SET status='queued', ready=?, updated=?, done=NULL, error=NULL,
                          manual_retries=1, attempts=0, cancel_requested=0 WHERE id=?""", (now,now,key))
            self._event(db, "manual_retry")

    def _transition(self, db, key, status, error, now, delay=0, result=None):
        terminal = status in _TERMINAL
        row = db.execute("SELECT started FROM audio_jobs WHERE id=?", (key,)).fetchone()
        db.execute("""UPDATE audio_jobs SET status=?,error=?,updated=?,ready=?,done=?,result=?,
                      lease=NULL,heartbeat=NULL,deadline=NULL,worker=NULL,started=NULL,cancel_requested=0,
                      progress=CASE WHEN ?='completed' THEN 100 ELSE progress END WHERE id=?""",
                   (status,error,now, now+delay, now if terminal else None,result,status,key))
        self._event(db, status)
        if row and row[0] is not None:
            self._duration(db, "processing", max(0, now-row[0]))

    def beat(self, worker):
        with self.accounts.connection(write=True) as db:
            now = self.clock()
            db.execute("DELETE FROM audio_workers WHERE seen<?", (now-3600,))
            db.execute("""INSERT INTO audio_workers VALUES (?,?) ON CONFLICT(id)
                          DO UPDATE SET seen=excluded.seen""", (worker,now))

    def claim(self, worker, *, cpu_only=False):
        with self.accounts.connection(write=True) as db:
            now = self.clock()
            self.check_schema(db)
            expired = db.execute("""SELECT id,attempts,max_attempts,cancel_requested,owner,status
                FROM audio_jobs WHERE (status='running' AND (lease<=? OR deadline<=?))
                OR (status IN ('queued','running','retry_wait') AND cancel_requested=1)
                OR (status IN ('queued','running','retry_wait') AND NOT EXISTS
                  (SELECT 1 FROM users WHERE users.id=audio_jobs.owner AND active=1))""", (now,now)).fetchall()
            for key,attempts,maximum,cancel,owner,status in expired:
                active = db.execute("SELECT active FROM users WHERE id=?", (owner,)).fetchone() == (1,)
                if cancel or not active:
                    self._transition(db,key,"cancelled","permission",now)
                else:
                    self._transition(db,key,"retry_wait" if attempts<maximum else "failed","timeout",now)
                    if status=="running":
                        self._event(db,"recovered")
            count = db.execute("SELECT count(*) FROM audio_jobs WHERE status='running'").fetchone()[0]
            if count >= self.limits.running:
                return None
            # Prefer owners with no current work, then FIFO among eligible submissions.
            row = db.execute("""SELECT j.id,j.created FROM audio_jobs j
                WHERE j.status IN ('queued','retry_wait') AND j.ready<=?
                AND (NOT ? OR json_extract(j.settings, '$.device') != 'cuda')
                ORDER BY EXISTS(SELECT 1 FROM audio_jobs r WHERE r.status='running' AND r.owner=j.owner),
                         j.ready,j.created LIMIT 1""",(now,cpu_only)).fetchone()
            if not row:
                return None
            key, created = row
            self._duration(db, "wait", max(0,now-created))
            return Job(*db.execute(f"""UPDATE audio_jobs SET status='running', worker=?, generation=generation+1,
                         attempts=attempts+1, started=?,updated=?,heartbeat=?,lease=?,deadline=?
                         WHERE id=? RETURNING {_COLUMN_NAMES}""",
                         (worker,now,now,now,now+self.limits.lease,now+self.limits.deadline,key)).fetchone())

    def _owned_attempt(self, db, job):
        now = self.clock()
        row = db.execute("""SELECT lease,deadline,cancel_requested,u.active FROM audio_jobs j
            JOIN users u ON u.id=j.owner WHERE j.id=? AND j.owner=? AND j.status='running'
            AND j.generation=? AND j.worker=?""",(job.id,job.owner,job.generation,job.worker)).fetchone()
        if not row or row[0]<=now or row[1]<=now:
            raise LeaseLost()
        if row[2] or not row[3]:
            raise LeaseLost()
        return now

    def renew(self, job):
        with self.accounts.connection(write=True) as db:
            now = self._owned_attempt(db,job)
            db.execute("UPDATE audio_jobs SET heartbeat=?,lease=?,updated=? WHERE id=?",
                       (now,min(job.deadline,now+self.limits.lease),now,job.id))

    def progress(self, job, stage, value):
        if stage not in STAGES or not 0<=value<100:
            raise ValueError("Invalid progress")
        with self.accounts.connection(write=True) as db:
            now = self._owned_attempt(db,job)
            db.execute("UPDATE audio_jobs SET stage=?,progress=?,updated=? WHERE id=?",(stage,value,now,job.id))

    def checkpoints(self, job):
        with self.accounts.connection() as db:
            self._owned_attempt(db,job)
            return db.execute("SELECT stage,generation,digest FROM audio_checkpoints WHERE job=?",
                              (job.id,)).fetchall()

    def checkpoint(self, job, stage, digest):
        if stage not in STAGES:
            raise ValueError("Invalid stage")
        with self.accounts.connection(write=True) as db:
            self._owned_attempt(db,job)
            db.execute("""INSERT INTO audio_checkpoints VALUES (?,?,?,?) ON CONFLICT(job,stage) DO UPDATE
                          SET generation=excluded.generation,digest=excluded.digest""",
                       (job.id,stage,job.generation,digest))

    def complete(self, job, generation, folder):
        with self.accounts.connection(write=True) as db:
            now = self._owned_attempt(db,job)
            row = db.execute("SELECT generation FROM audio_checkpoints WHERE job=? AND stage='export'",
                             (job.id,)).fetchone()
            if row != (generation,):
                raise LeaseLost()
            self._transition(db,job.id,"completed",None,now,result=json.dumps([generation,folder]))

    def fail(self, job, code, transient=False):
        if code not in ERRORS:
            raise ValueError("Invalid error category")
        with self.accounts.connection(write=True) as db:
            now = self._owned_attempt(db,job)
            retry = transient and job.attempts < job.max_attempts
            self._transition(db,job.id,"retry_wait" if retry else "failed",code,now,
                             delay=2**(job.attempts-1) if retry else 0)


QUEUE_BUCKETS = (.1,.5,1,2.5,5,15,30,60,120,300,600,1800,3600,7200)


def sync_directory(path):
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
