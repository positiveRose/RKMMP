"""Single-owner ASGI boundary for the local Streamlit app."""
from hashlib import file_digest
from hmac import compare_digest
import os
import re
import sqlite3
from starlette.concurrency import run_in_threadpool
import secrets
from threading import Lock
from time import monotonic

from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response

from src.access import ID, private_path
from src.audio_checkpoint import checksum
from src.local_preview import Downloads
from src.audio_processor import SUPPORTED

DEFAULT_PORT = 8510
HOST = f"127.0.0.1:{DEFAULT_PORT}"
ORIGIN = "http://" + HOST
COOKIE = "rkmmp_local"
LOGIN = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="referrer" content="no-referrer"><title>РКММП</title>
<body><main><h1>РКММП</h1><p id="status">Для входа нажмите Enter в окне запуска.</p></main>
<script nonce="NONCE">
const ticket = location.hash.slice(1);
if (ticket) {
  history.replaceState(null, "", "/");
  document.getElementById("status").textContent = "Проверяем доступ…";
  fetch("/_local/login", {method:"POST", body:ticket, credentials:"same-origin",
     headers:{"Content-Type":"text/plain"}, redirect:"error"}).then(response => {
    if (response.ok) location.replace("/");
    else document.getElementById("status").textContent = "Ссылка устарела. Нажмите Enter в окне запуска.";
  }).catch(() => document.getElementById("status").textContent = "Не удалось подключиться. Повторите вход.");
}
</script></body></html>"""


class RecordingResponse(Response):
    """Verify and stream the same open file, including for browser byte ranges."""

    def __init__(self, path, digest, limit, media_type):
        super().__init__(media_type=media_type, headers={
            "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
            "Cross-Origin-Resource-Policy": "same-origin", "Cache-Control": "no-store",
            "Accept-Ranges": "bytes"})
        self.path, self.digest, self.limit = path, digest, limit

    def verify(self, file):
        size = os.fstat(file.fileno()).st_size
        if size > self.limit or file_digest(file, "sha256").hexdigest() != self.digest:
            raise ValueError("Запись повреждена")
        return size

    def waveform(self):
        """Bounded PCM peaks, computed only for the authorized recording on request."""
        import numpy as np
        import soundfile as sf

        with self.path.open("rb") as file:
            self.verify(file)
            file.seek(0)
            with sf.SoundFile(file) as sound:
                if (sound.format != "WAV" or sound.channels not in (1, 2)
                        or not 0 < sound.frames <= 14400 * 48000 or not 0 < sound.samplerate <= 48000
                        or sound.frames > 14400 * sound.samplerate):
                    return None
                count = min(512, sound.frames)
                peaks = []
                for i in range(count):
                    remaining = (i + 1) * sound.frames // count - i * sound.frames // count
                    peak = 0.0
                    while remaining:
                        take = min(remaining, 65536)
                        block = sound.read(take, dtype="float32")
                        if len(block) != take:
                            raise ValueError("Повреждена звуковая дорожка.")
                        block_peak = float(np.max(np.abs(block)))
                        if not np.isfinite(block_peak):
                            raise ValueError("Недоступна звуковая волна.")
                        peak = max(peak, block_peak)
                        remaining -= take
                    peaks.append(round(min(peak, 1.0), 4))
        return peaks

    @staticmethod
    def bounds(value, size):
        if value is None:
            return 0, size
        match = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", value.strip())
        if not match or not any(match.groups()):
            raise ValueError
        left, right = match.groups()
        start = int(left) if left else max(0, size - int(right))
        stop = min(size, int(right) + 1) if left and right else size
        if start >= stop:
            raise ValueError
        return start, stop

    async def __call__(self, scope, receive, send):
        try:
            file = await run_in_threadpool(self.path.open, "rb")
        except OSError:
            return await Response(status_code=404, headers={"Cache-Control": "no-store"})(scope, receive, send)
        with file:
            try:
                size = await run_in_threadpool(self.verify, file)
            except (OSError, ValueError):
                return await Response(status_code=404, headers={"Cache-Control": "no-store"})(scope, receive, send)
            headers = Request(scope).headers
            # This private response has no validators, so If-Range cannot match.
            ranges = [] if "if-range" in headers else headers.getlist("range")
            try:
                start, stop = self.bounds(",".join(ranges) if ranges else None, size)
            except ValueError:
                self.headers["Content-Range"] = f"bytes */{size}"
                self.status_code = 416
                return await super().__call__(scope, receive, send)
            if ranges:
                self.status_code = 206
                self.headers["Content-Range"] = f"bytes {start}-{stop - 1}/{size}"
            self.headers["Content-Length"] = str(stop - start)
            await send({"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers})
            if scope["method"] == "HEAD" or stop == start:
                return await send({"type": "http.response.body", "body": b""})
            file.seek(start)
            remaining = stop - start
            while remaining:
                chunk = await run_in_threadpool(file.read, min(64 * 1024, remaining))
                if not chunk:
                    raise ConnectionAbortedError("Recording truncated")
                remaining -= len(chunk)
                await send({"type": "http.response.body", "body": chunk, "more_body": bool(remaining)})


class LocalSession:
    def __init__(self, app, *, port=DEFAULT_PORT, store=None):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid local port")
        self.host = f"127.0.0.1:{port}"
        self.origin = "http://" + self.host
        self.store = store
        self.app = app
        self.lock = Lock()
        self.downloads = Downloads()
        self.ticket = ""
        self.sessions = {}
        self.deadline = 0

    def issue(self):
        with self.lock:
            self.ticket = secrets.token_urlsafe(32)
            self.deadline = monotonic() + 90
            return self.origin + "/_local/start#" + self.ticket

    def redeem(self, value):
        with self.lock:
            if not self.ticket or monotonic() >= self.deadline or not compare_digest(value, self.ticket.encode()):
                return None
            self.ticket = ""
            now = monotonic()
            self.sessions = {key: expires for key, expires in self.sessions.items() if expires > now}
            session = secrets.token_urlsafe(32)
            self.sessions[session] = now + 12 * 3600
            return session

    def valid(self, value):
        return bool(value and self.sessions.get(value, 0) > monotonic())

    def recording(self, key, *, cleaned=False):
        # Only a job identifier can cross this boundary. Never resolve a browser path.
        if self.store is None or not ID.fullmatch(key):
            return Response(status_code=404)
        try:
            self.store.renew()
            data = self.store.audio.result(key)
            media = self.store.recording_info(key, data)
            if not media:
                return Response(status_code=404)
            source, digest = media
            job = self.store.job(key, data)
            limit = self.store.audio.queue.limits.upload_mib * 1024**2
            if cleaned:
                if checksum(source) != digest:
                    return Response(status_code=404)
                source = self.cleaned(key, data)
                if source is None:
                    return Response(status_code=404)
                digest = data.metadata["enhancement"]["sha256"]
            if cleaned or source != self.store.audio.queue.input_file(job):
                limit = job.duration_limit * 32000 + 4096
            if source.suffix not in SUPPORTED:
                return Response(status_code=404)
            mime = {".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".mp4": "video/mp4"}
            return RecordingResponse(source, digest, limit, mime.get(source.suffix, "audio/" + source.suffix[1:]))
        except (OSError, ValueError, RuntimeError, sqlite3.Error, KeyError, TypeError):
            return Response(status_code=404)

    def waveforms(self, key, *, cleaned):
        result = {}
        for track in (["recording", "cleaned"] if cleaned else ["recording"]):
            media = self.recording(key, cleaned=track == "cleaned")
            if isinstance(media, RecordingResponse) and media.path.suffix == ".wav":
                peaks = media.waveform()
                if peaks:
                    result[track] = peaks
        self.store.access.principal()
        return result

    def cleaned(self, key, dialogue):
        import json
        details = dialogue.metadata.get("enhancement")
        if not details or details["revision"] != 1:
            return None
        job = self.store.job(key, dialogue)
        queue = self.store.audio.queue
        with self.store.access.accounts.connection() as db:
            row = db.execute("SELECT generation,digest FROM audio_checkpoints WHERE job=? AND stage='prepare'",
                             (job.id,)).fetchone()
        if row is None:
            return None
        generation, digest = row
        folder = queue.attempt_root(job, generation)
        meta = private_path(folder / "prepare.json")
        raw = meta.read_bytes()
        from hashlib import sha256
        if sha256(raw).hexdigest() != digest:
            return None
        checkpoint = json.loads(raw)
        context = checkpoint["context"]
        if (context["owner"] != job.owner or context["input"] != job.digest or context["job"] != job.id
                or context["settings"] != job.settings or context["enhancement_revision"] != details["revision"]
                or checkpoint["value"]["digest"] != details["sha256"]):
            return None
        path = private_path(folder / "prepared.wav")
        if path.stat().st_size > job.duration_limit * 32000 + 4096:
            return None
        return path

    def media_sender(self, session, send):
        async def checked(message):
            if self.store is not None:
                try:
                    await run_in_threadpool(self.store.access.principal)
                except (OSError, sqlite3.Error):
                    raise ConnectionAbortedError("Local access revoked") from None
            if not self.valid(session):
                # Stop the transfer instead of returning a truncated successful response.
                raise ConnectionAbortedError("Local session expired")
            await send(message)
        return checked

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        headers = scope["headers"]
        host = [v for k, v in headers if k == b"host"]
        origin = [v for k, v in headers if k == b"origin"]
        same = origin == [self.origin.encode()]
        allowed = (host == [self.host.encode()] and scope.get("client", ("",))[0] == "127.0.0.1"
                   and (not origin or same)
                   and not any(k == b"sec-fetch-site" and v in (b"cross-site", b"same-site")
                               for k, v in headers))
        if scope["type"] == "websocket":
            import asyncio
            token = Request(scope | {"type": "http"}).cookies.get(COOKIE)
            if not (allowed and same and self.valid(token)):
                return await send({"type": "websocket.close", "code": 1008})
            try:
                async with asyncio.timeout(self.sessions[token] - monotonic()):
                    return await self.app(scope, receive, send)
            except TimeoutError:
                return await send({"type": "websocket.close", "code": 1008})

        request = Request(scope, receive)
        response = Response(status_code=403)
        if allowed and request.url.path == "/_local/login" and request.method == "POST":
            if (same and request.headers.get("content-length") == "43"
                    and request.headers.get("content-type", "").split(";")[0] == "text/plain"):
                value = await request.body()
                if session := self.redeem(value):
                    response = Response(status_code=204)
                    response.set_cookie(COOKIE, session, httponly=True, samesite="strict")
        elif allowed and self.valid(request.cookies.get(COOKIE)) and request.url.path != "/_local/start":
            page = request.url.path.strip("/")
            if request.url.path.startswith(("/_local/recording/", "/_local/cleaned/")):
                if request.method in ("GET", "HEAD") and not request.url.query:
                    _, _, kind, key = request.url.path.split("/", 3)
                    response = await run_in_threadpool(self.recording, key, cleaned=kind == "cleaned")
                    if not self.valid(request.cookies.get(COOKIE)):
                        response = Response(status_code=403)
            elif request.url.path.startswith("/_local/download/"):
                if request.method == "GET" and not request.url.query and "range" not in request.headers:
                    key = request.url.path.removeprefix("/_local/download/")
                    return await self.downloads.send(self, request.cookies.get(COOKIE), key, scope, receive, send)
            elif request.method == "GET" and page in {"audio", "transcripts", "documents", "questions",
                                                    "history", "monitoring", "settings"}:
                response = RedirectResponse("/?page=" + page)
            elif request.method in ("GET", "HEAD") or same:
                async def no_cache(message):
                    if message["type"] == "http.response.start":
                        message["headers"] = [(k, v) for k, v in message["headers"] if k != b"cache-control"]
                        message["headers"].extend([(b"cache-control", b"no-store"),
                                                   (b"referrer-policy", b"no-referrer"),
                                                   (b"x-frame-options", b"DENY")])
                    await send(message)
                return await self.app(scope, receive, no_cache)
        elif allowed and request.method == "GET" and request.url.path in ("/", "/_local/start"):
            nonce = secrets.token_urlsafe(18)
            response = HTMLResponse(LOGIN.replace("NONCE", nonce), headers={
                "Content-Security-Policy": f"default-src 'none'; script-src 'nonce-{nonce}'; "
                                           "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
                "Referrer-Policy": "no-referrer"})
        response.headers["Cache-Control"] = "no-store"
        if isinstance(response, RecordingResponse):
            send = self.media_sender(request.cookies.get(COOKIE), send)
        await response(scope, receive, send)
