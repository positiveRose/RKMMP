"""Local-only preview and one-use download. No uploaded media goes to shared Streamlit storage."""
from contextlib import contextmanager
import subprocess
from dataclasses import dataclass
from hashlib import sha256
import sqlite3
from weakref import ref
import re
from threading import Lock
from time import monotonic
from uuid import uuid4

from starlette.concurrency import run_in_threadpool
from starlette.responses import Response

from src.access import ID, private_path
from src.audio_checkpoint import checksum, process_lock
from src.audio_processor import SUPPORTED, prepare_audio


@dataclass(frozen=True)
class Upload:
    suffix: str
    payload: bytes
    options: object

    def __post_init__(self):
        if self.suffix not in SUPPORTED or type(self.payload) is not bytes:
            raise ValueError("Недопустимый формат записи.")


def _clean(folder):
    # Only managed preview files. Never recursively delete an arbitrary directory.
    entries = [private_path(entry) for entry in folder.iterdir()]
    for entry in entries:
        if not entry.is_file() or not re.fullmatch(r"audio_[0-9a-f]{32}\.wav|source\.[a-z0-9]+", entry.name):
            raise ValueError("Неизвестный файл в каталоге предпрослушивания.")
        if entry.name.startswith("source.") and entry.suffix not in SUPPORTED:
            raise ValueError("Неизвестный формат записи.")
    for entry in entries:
        entry.unlink()
    folder.rmdir()


def _recover(store, root):
    # The caller holds preview.lock. A saved reservation is the only authority
    # to remove a scratch directory, including after an interrupted launch.
    with store.access.accounts.connection(write=True) as db:
        owner = store.access.accounts._principal(db, store.access.identity).id
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='local_previews'").fetchone():
            return
        for key, in db.execute("SELECT id FROM local_previews WHERE owner=?", (owner,)).fetchall():
            if not ID.fullmatch(key):
                raise ValueError("Повреждена запись предпрослушивания.")
            folder = private_path(root / ("preview-" + key))
            if folder.exists():
                _clean(folder)
            db.execute("DELETE FROM local_previews WHERE id=? AND owner=?", (key, owner))


def recover_previews(store):
    root = private_path(store.root / "tmp")
    root.mkdir(exist_ok=True, mode=0o700)
    with process_lock(root / "preview.lock"):
        _recover(store, root)


@contextmanager
def scratch(store, upload, *, timeout=60):
    store.renew()
    queue = store.audio.queue
    limits = queue.limits
    size = len(upload.payload)
    if not 0 < size <= limits.upload_mib * 1024**2:
        raise ValueError("Превышен размер файла.")
    root = private_path(store.root / "tmp")
    root.mkdir(exist_ok=True, mode=0o700)
    with process_lock(root / "preview.lock"):
        _recover(store, root)
        # Admission and preview share the queue's storage accounting.
        def cleanup(key):
            folder = private_path(root / ("preview-" + key))
            if folder.exists():
                _clean(folder)

        def prepare(key):
            # Reject collisions before registering ownership for crash recovery.
            folder = private_path(root / ("preview-" + key))
            if folder.exists():
                raise FileExistsError("Каталог предпрослушивания уже существует.")

        with queue.scratch(store.access.identity, size + 3 * (limits.duration * 32000 + 4096),
                           cleanup=cleanup, prepare=prepare) as key:
            folder = root / ("preview-" + key)
            folder.mkdir(mode=0o700)
            source = folder / ("source" + upload.suffix)
            with source.open("xb") as file:
                file.write(upload.payload)
            before = sha256(upload.payload).hexdigest()
            if checksum(source) != before:
                raise ValueError("Повреждён исходный файл.")
            def run(command, **kwargs):
                kwargs["timeout"] = min(timeout, kwargs["timeout"])
                return subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kwargs)
            decoded, duration = prepare_audio(source, folder, max_duration=limits.duration, runner=run)
            yield source, decoded, duration
            if checksum(source) != before:
                raise ValueError("Исходный файл изменился.")



def listen(store, upload, start):
    from src.audio_enhancement import diagnose, preview, probe_source
    with scratch(store, upload) as (source, decoded, duration):
        info = probe_source(source)
        level = diagnose(decoded, max_duration=store.audio.queue.limits.duration)
        original, filtered = preview(decoded, upload.options, start=start,
                                     max_duration=store.audio.queue.limits.duration)
    return info, level, original, filtered


def preview_players(original, processed):
    from base64 import b64encode
    import streamlit as st

    # Short clips go only to this session. Keep playback across queue refreshes.
    render = st.components.v2.component("rkmmp_preview", js="""
    export default function({ parentElement, data }) {
      const clips = [data.original, data.processed].filter(Boolean);
      const current = parentElement.querySelectorAll('audio');
      if (current.length === clips.length &&
          clips.every((clip, i) => current[i].getAttribute('src') === clip)) return;
      parentElement.replaceChildren();
      clips.forEach((clip, i) => {
        const audio = document.createElement('audio');
        audio.setAttribute('aria-label', i ? 'После обработки' : 'Оригинал');
        audio.controls = true;
        audio.src = clip;
        audio.style.width = '100%';
        audio.onplay = () => {
          for (const other of parentElement.querySelectorAll('audio')) if (other !== audio) other.pause();
        };
        const title = document.createElement('span');
        title.textContent = audio.getAttribute('aria-label');
        title.style.display = 'block';
        title.style.margin = '.5rem 0';
        parentElement.append(title, audio);
      });
    }
    """)
    def url(clip):
        return "data:audio/wav;base64," + b64encode(clip).decode("ascii") if clip else ""
    render(key="preview_players", data={"original": url(original), "processed": url(processed)})


class Downloads:
    """Short-lived references to immutable uploads, bound to the authenticated session."""
    def __init__(self):
        self.lock = Lock()
        self.pending = {}

    def register(self, gate, session, upload):
        if not gate.valid(session) or not upload.options.enabled:
            raise ValueError("Недоступная запись.")
        key = uuid4().hex
        with self.lock:
            self.pending = {k: v for k, v in self.pending.items()
                            if v[0] > monotonic() and gate.valid(v[1]) and v[2]() is not None}
            if len(self.pending) >= 4:
                raise ValueError("Завершите предыдущую загрузку.")
            self.pending[key] = (monotonic() + 120, session, ref(upload))
        return key

    def discard(self, key):
        with self.lock:
            self.pending.pop(key, None)

    async def send(self, gate, session, key, scope, receive, send):
        from src.audio_enhancement import enhance
        from src.local_session import RecordingResponse
        from contextlib import ExitStack
        headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                   "Cross-Origin-Resource-Policy": "same-origin", "Referrer-Policy": "no-referrer"}
        with self.lock:
            entry = self.pending.get(key)
            if entry and entry[1] == session:
                self.pending.pop(key)
            else:
                entry = None
        response = Response(status_code=404, headers=headers)
        stack = ExitStack()
        try:
            if entry and entry[0] > monotonic() and gate.valid(session) and (upload := entry[2]()):
                def convert():
                    source, decoded, _ = stack.enter_context(scratch(gate.store, upload, timeout=180))
                    limits = gate.store.audio.queue.limits
                    target = decoded.with_name(f"audio_{uuid4().hex}.wav")
                    enhance(decoded, target, upload.options, max_duration=limits.duration,
                            reserve=limits.reserve_mib * 1024**2)
                    if checksum(source) != sha256(upload.payload).hexdigest():
                        raise ValueError("Исходный файл изменился.")
                    gate.store.renew()
                    if not gate.valid(session):
                        return Response(status_code=403, headers=headers)
                    response = RecordingResponse(target, checksum(target), limits.duration * 32000 + 4096,
                                                 "audio/wav")
                    response.headers["Content-Disposition"] = 'attachment; filename="cleaned.wav"'
                    return response
                try:
                    response = await run_in_threadpool(convert)
                except (ValueError, RuntimeError, OSError, sqlite3.Error):
                    response = Response("Не удалось подготовить запись. Проверьте файл и свободное место.",
                                        status_code=422, headers=headers)
            if isinstance(response, RecordingResponse):
                send = gate.media_sender(session, send)
            await response(scope, receive, send)
        finally:
            await run_in_threadpool(stack.close)
