"""Single-owner ASGI boundary for the local Streamlit app."""
from hmac import compare_digest
import sqlite3
from starlette.concurrency import run_in_threadpool
import secrets
from threading import Lock
from time import monotonic

from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, RedirectResponse, Response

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
            source = self.store.recording(key, data)
            if source and cleaned:
                source = self.cleaned(key, data)
            if source is None or source.suffix not in SUPPORTED:
                return Response(status_code=404)
            mime = {".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".mp4": "video/mp4"}
            return FileResponse(source, media_type=mime.get(source.suffix, "audio/" + source.suffix[1:]),
                                headers={"X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
                                         "Cross-Origin-Resource-Policy": "same-origin"})
        except (OSError, ValueError, RuntimeError, sqlite3.Error, KeyError, TypeError):
            return Response(status_code=404)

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
        if path.stat().st_size > job.duration_limit * 32000 + 4096 or checksum(path) != details["sha256"]:
            return None
        return path

    def media_sender(self, session, send):
        async def checked(message):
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
        if isinstance(response, FileResponse):
            send = self.media_sender(request.cookies.get(COOKIE), send)
        await response(scope, receive, send)
