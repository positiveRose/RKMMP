"""Owner-scoped web application storage. CLI and research entry points use their own paths."""
from contextlib import contextmanager
from heapq import nlargest
from hashlib import sha256
from dataclasses import replace
import os
import json
import sqlite3
from pathlib import Path
from uuid import uuid4

from src.access import ID, Denied, forbid, private_path, private_sqlite
from src.audio_jobs import AudioQueue, JobRejected
from src.audio_checkpoint import artifact_files, MAX_SESSION_EXPORT
from src.audio_processor import SUPPORTED
from src.document_export import docx_paragraphs, export_documents, plain_text
from src.models import Dialogue
from src.observability import observe_retrieval
from src.pipeline import process_recording
from src.rag.documents import docx_text, load_document, safe_name
from src.rag.search import BM25, ChunkConfig, Dense, Hybrid, SearchFilter, split_document
from src.rag.store import Store

CONFIG = ChunkConfig("C1", 64, 12)
FORMATS = {"txt": "text/plain", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
           "json": "application/json"}


class RagWorkspace:
    def __init__(self, access):
        self.access = access
        directory = access.directory()
        self.owner = directory.name
        self.store = Store(directory / "rag.sqlite", guard=private_sqlite,
                           authorize_write=self._authorize_write)

    @contextmanager
    def _authorize_write(self):
        accounts = self.access.accounts
        with accounts.connection(write=True) as db:
            principal = accounts._principal(db, self.access.identity)
            if principal.id != self.owner:
                forbid()
            yield

    def documents(self):
        self.access.principal()
        return self.store.documents()

    def versions(self, document_id):
        self.access.principal()
        return self.store.versions(document_id)

    def put(self, name, raw, target=None, version=None, *, recording=None):
        self.access.principal()
        if target is not None and (not version or (target, version) not in self.snapshot()):
            forbid()
        document = load_document(name, raw, target)
        if recording:
            job, reference = recording
            document = replace(document, metadata={**document.metadata, "recording": job, "transcript": reference})
        return self.store.put(document, replace_version=version)

    def delete(self, target, version):
        self.access.principal()
        return self.store.delete(target, version)

    def snapshot(self):
        self.access.principal()
        return self.store.current_snapshot()

    def verify(self, snapshot):
        if self.snapshot() != snapshot:
            forbid()

    def search(self, query, method, k, filters: SearchFilter, provider=None, rebuild=False, *, scoped=False):
        docs = self.documents()
        snapshot = self.store.snapshot(docs)
        with observe_retrieval(method.lower()) as retrieval:
            chunks = [chunk for doc in docs for chunk in split_document(doc, CONFIG)]
            indices = list(filters.indices(docs, chunks))
            selected = [chunks[i] for i in indices]
            if scoped and (filters.speaker is not None or filters.interval is not None):
                selected = list(filters.scoped_chunks(selected))
                chunks = selected
                indices = list(range(len(selected)))
            lexical = BM25(selected)
            if method == "BM25":
                index = lexical
            else:
                if method not in {"Dense", "Hybrid"} or provider is None:
                    raise ValueError("Invalid search configuration")
                all_vectors = self.store.dense_index(docs, chunks, provider, rebuild=rebuild)
                dense = Dense(selected, provider, all_vectors.matrix[indices])
                index = dense if method == "Dense" else Hybrid(lexical, dense)
            hits = index.search(query, k)
            self.access.principal()
            retrieval.results(len(hits))
        return snapshot, hits


class AudioWorkspace:
    def __init__(self, access):
        self.access = access
        self.queue = AudioQueue(access.accounts)

    def enqueue(self, name, payload, settings, *, correlation_id=None):
        return self.queue.submit(self.access.identity,name,payload,settings,correlation_id=correlation_id)

    def jobs(self, *, completed_only=False, offset=0):
        try:
            self.queue.ready()
            return self.queue.list(self.access.identity, completed_only=completed_only, offset=offset)
        except (sqlite3.Error,JobRejected):
            return None

    def _folder(self, name):
        return private_path(self.access.directory() / name)

    def record(self, name, payload, settings, progress=None):
        suffix = Path(safe_name(name)).suffix.lower()
        if suffix not in SUPPORTED:
            raise ValueError("Unsupported recording format")
        home = self._folder("inputs") / uuid4().hex
        home.mkdir(parents=True, mode=0o700, exist_ok=False)
        source = home / ("source" + suffix)
        pending = home / "upload.pending"
        try:
            with pending.open("xb") as handle:
                handle.write(payload)
            pending.rename(source)
        finally:
            pending.unlink(missing_ok=True)
        outputs = self._folder("results")
        work = self._folder("work")
        work.mkdir(parents=True, mode=0o700, exist_ok=True)
        _, paths = process_recording(source, settings, progress, source_name=safe_name(name),
                                     output_dir=outputs, temporary_dir=work)
        return self._reference(paths)

    def _reference(self, paths):
        folder = Path(paths["json"]).parent
        if folder.parent != self._folder("results"):
            forbid()
        return folder.name

    def _file(self, reference, extension):
        if (type(reference) is not str or reference in {"", ".", ".."}
                or reference[-1:] in {" ", "."} or any(x in reference for x in ("/", "\\", ":"))
                or extension not in FORMATS):
            forbid()
        if ID.fullmatch(reference):
            job = self.queue.get(self.access.identity,reference)
            if job.status!="completed" or not job.result:
                forbid()
            generation,folder = json.loads(job.result)
            target = artifact_files(self.queue,job,generation,folder)[extension]
        else:
            target = private_path(self._folder("results") / reference / ("transcript." + extension))
        if not target.is_file() or target.stat().st_size > MAX_SESSION_EXPORT:
            forbid()
        return target

    def job_count(self, *, completed_only=False):
        try:
            return self.queue.count(self.access.identity, completed_only=completed_only)
        except (sqlite3.Error, JobRejected):
            return 0

    def _manual_results(self):
        outputs = self._folder("results")
        if not outputs.exists():
            return
        with os.scandir(outputs) as entries:
            for entry in entries:
                candidate = outputs / entry.name
                if candidate.name.endswith(".pending"):
                    continue
                try:
                    file = private_path(candidate / "transcript.json")
                    if file.is_file() and file.stat().st_size <= MAX_SESSION_EXPORT:
                        yield candidate.name
                except (Denied, FileNotFoundError):
                    continue

    def result_count(self):
        return self.job_count(completed_only=True) + sum(1 for _ in self._manual_results())

    def completed(self, *, offset=0):
        if type(offset) is not int or offset < 0:
            raise ValueError("Invalid result offset")
        count = self.job_count(completed_only=True)
        page = [job.id for job in self.jobs(completed_only=True, offset=offset) or ()]
        if len(page) < 50:
            first = max(0, offset - count)
            # Bound memory even for a large collection of manually edited versions.
            before = None
            while first:
                batch = nlargest(min(50, first), (name for name in self._manual_results()
                                                 if before is None or name < before))
                if not batch:
                    return tuple(page)
                first -= len(batch)
                before = batch[-1]
            page.extend(nlargest(50 - len(page), (name for name in self._manual_results()
                                                 if before is None or name < before)))
        return tuple(page)

    def result(self, reference):
        return Dialogue.from_dict(json.loads(self.read(reference, "json").decode("utf-8")))

    def save(self, reference, dialogue, *, revision_id=None):
        self._file(reference, "json")
        if revision_id is not None:
            saved = next((name for name in self._manual_results() if name.endswith("_" + revision_id)), None)
            if saved is not None:
                from zipfile import BadZipFile
                text = plain_text(dialogue)
                try:
                    digest = private_path(self._file(saved, "docx").with_suffix(".docx.sha256"))
                    docx = self.read(saved, "docx")
                    if digest.exists():
                        with digest.open("rb") as stream:
                            valid_docx = stream.read(65) == sha256(docx).hexdigest().encode("ascii")
                    else:
                        # Versions created before the checksum was introduced.
                        valid_docx = docx_text(docx) == docx_paragraphs(text)
                    valid = (valid_docx and self.result(saved).to_dict() == dialogue.to_dict()
                             and self.read(saved, "txt") == text.replace("\n", os.linesep).encode())
                except (BadZipFile, KeyError, ValueError, OSError):
                    valid = False
                if not valid:
                    raise ValueError("Сохранённая версия повреждена")
                return saved
        paths = export_documents(dialogue, self._folder("results"), max_bytes=MAX_SESSION_EXPORT,
                                 revision_id=revision_id)
        return self._reference(paths)

    def read(self, reference, extension):
        with self._file(reference, extension).open("rb") as handle:
            payload = handle.read(MAX_SESSION_EXPORT + 1)
        if len(payload) > MAX_SESSION_EXPORT:
            forbid()
        return payload
