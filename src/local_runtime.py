"""Lifecycle of the local site. No public socket, dotenv or OIDC fallback."""
from contextlib import ExitStack, suppress
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
from threading import Event, Thread
from time import monotonic
from urllib.request import build_opener, ProxyHandler
from uuid import uuid4
import webbrowser

from src.child_environment import child_environment
from src.local_session import COOKIE, DEFAULT_PORT, LocalSession
from src.local_store import LocalStore
from src.windows_stand import contain_native_processes, reachable

ROOT = Path(__file__).resolve().parents[1]
CLIENT = build_opener(ProxyHandler({}))
_current = None


def current():
    import streamlit as st
    from src.streamlit_auth import transport_safe
    if (_current is None or not _current.session.valid(st.context.cookies.get(COOKIE))
            or not transport_safe()):
        st.error("Откройте сайт через run_local.py.")
        st.stop()
    _current.store.renew()
    return _current


class Services:
    def __init__(self, store, monitoring):
        self.store = store
        self.monitoring = monitoring
        self.stop = Event()
        self.processes = {}
        self.marker = store.root / "tmp" / uuid4().hex
        self.ready_event = Event()
        self.e5_checked = False
        self.port = 9476

    def start_worker(self):
        env = child_environment("worker")
        env.update(RKMMP_WORKER_STOP_FILE=str(self.marker))
        if self.monitoring:
            env["RKMMP_METRICS_PORT"] = str(self.port)
        self.processes["worker"] = subprocess.Popen(
            [sys.executable, "-B", "-m", "src.job_worker", "--export-queue"], cwd=ROOT, env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)

    def supervise(self):
        failures = 0
        started = monotonic()
        while not self.stop.wait(1):
            process = self.processes.get("worker")
            if process and process.poll() is None:
                continue
            if monotonic() - started > 60:
                failures = 0
            failures += 1
            if self.stop.wait(min(30, 2 ** min(5, failures))):
                return
            started = monotonic()
            with suppress(OSError):
                self.start_worker()

    def start_monitor(self):
        from src.windows_monitoring import monitor_services
        from src.windows_stand import require_ports
        ports = dict(audio_metrics=9474, rag_metrics=9474, worker=self.port, prometheus=9091, grafana=3001)
        require_ports({"prometheus": 9091, "grafana": 3001})
        if not reachable(self.port, "/metrics"):
            raise RuntimeError("Worker metrics unavailable")
        for name in ("prometheus", "grafana"):
            _, cmd, variables, _, cwd = monitor_services(self.monitoring, self.store.root, ports, name)
            self.processes[name] = subprocess.Popen(
                cmd, cwd=cwd, env={**child_environment(name), **variables}, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)

    def ready(self, name):
        proc = self.processes.get(name)
        if proc is None or proc.poll() is not None:
            return False
        port, path = {"prometheus": (9091, "/-/ready"), "grafana": (3001, "/api/health")}[name]
        return reachable(port, path)

    def close(self):
        self.stop.set()
        if hasattr(self, "watcher"):
            self.watcher.join()
        with suppress(OSError):
            self.marker.touch()
        for name, process in reversed(self.processes.items()):
            if process.poll() is not None:
                continue
            try:
                if name != "worker":
                    process.terminate()
                process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                with suppress(OSError):
                    process.kill()
                    process.wait()
        with suppress(OSError):
            self.marker.unlink(missing_ok=True)

    def open_browser(self):
        try:
            opened = webbrowser.open(self.session.issue(), new=2)
        except (OSError, webbrowser.Error):
            opened = False
        if not opened:
            print("Не удалось открыть браузер. Проверьте браузер по умолчанию и нажмите Enter.")

    def launch_browser(self, server):
        deadline = monotonic() + 40
        while not self.stop.wait(.2) and monotonic() < deadline:
            if server.started:
                try:
                    with CLIENT.open(self.session.origin, timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    continue
        else:
            server.should_exit = True
            return
        self.ready_event.set()
        print("Сайт готов. Адрес", self.session.origin)
        print("Для повторного входа нажмите Enter. Для остановки нажмите Ctrl+C.")
        self.open_browser()
        if sys.stdin and sys.stdin.isatty():
            while not self.stop.is_set() and sys.stdin.readline():
                self.open_browser()


def serve(root, subject, monitoring, *, port=DEFAULT_PORT):
    import streamlit as st
    from streamlit import config
    import uvicorn
    from src.observability import start_metrics_server
    global _current
    os.chdir(root)
    config.get_config_options(force_reparse=True, options_from_flags={
        "server.address": "127.0.0.1", "server.port": port, "server.headless": True,
        "server.enableCORS": True, "server.enableXsrfProtection": True,
        "server.enableStaticServing": False, "server.fileWatcherType": "none",
        "server.cookieSecret": secrets.token_hex(32), "server.maxMessageSize": 128,
        "global.minCachedMessageSize": 1073741824, "browser.gatherUsageStats": False,
        "browser.serverAddress": "127.0.0.1", "browser.serverPort": port,
        "client.showErrorDetails": "none", "client.toolbarMode": "viewer", "secrets.files": [],
    })
    with ExitStack() as stack:
        listener = stack.enter_context(socket.socket())
        if os.name == "nt":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen(32)
        containment = contain_native_processes()
        store = LocalStore(root, subject)
        from src.local_preview import recover_previews
        recover_previews(store)
        services = Services(store, monitoring)
        stack.callback(services.close)
        _current = services
        if monitoring:
            try:
                from src.windows_stand import require_ports
                require_ports({"worker": services.port, "site": 9474})
            except RuntimeError:
                print("Порты мониторинга заняты. Сайт продолжает работу.")
                services.monitoring = None
        services.start_worker()
        services.watcher = Thread(target=services.supervise, daemon=True)
        services.watcher.start()
        if services.monitoring:
            try:
                os.environ["RKMMP_METRICS_PORT"] = "9474"
                if start_metrics_server():
                    for _ in range(40):
                        if reachable(services.port, "/metrics"):
                            break
                        services.stop.wait(.2)
                    services.start_monitor()
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError):
                print("Дополнительный мониторинг недоступен. Сайт продолжает работу.")
        services.session = LocalSession(st.App(str(ROOT / "local_app.py")), port=port, store=store)
        server = uvicorn.Server(uvicorn.Config(services.session, host="127.0.0.1", port=port,
                                                proxy_headers=False, access_log=False, log_level="warning",
                                                ws_max_size=128 * 1024**2, timeout_graceful_shutdown=4))
        Thread(target=services.launch_browser, args=(server,), daemon=True).start()
        server.run(sockets=[listener])
        if not server.started or not services.ready_event.is_set():
            raise RuntimeError("Server startup failed")
