"""Process-local operational telemetry with bounded labels and a loopback exporter."""
import atexit
from bisect import bisect_left
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from logging.handlers import RotatingFileHandler
from math import isfinite
import os
import re
from pathlib import Path
import sqlite3
import subprocess
from queue import Empty, Full, Queue
from threading import Condition, Event, RLock, Thread
from time import perf_counter
from uuid import uuid4

_OPERATION = frozenset(("audio", "retrieval", "generation", "import", "delete", "store",
                        "audio_upload", "manual_export", "download"))
_STAGE = frozenset(("prepare", "diarization", "transcription", "alignment", "export"))
_BACKEND = frozenset(("bm25", "dense", "hybrid", "deepseek", "local"))
_DEVICE = frozenset(("cpu", "cuda", "auto"))
_ANSWERS = frozenset(("answered", "partial", "insufficient", "conflicting", "ambiguous"))
_ERROR = frozenset(("timeout", "validation", "database", "dependency", "io", "network",
                    "rate_limit", "rejected", "provider", "invalid_response", "worker", "internal"))
_DURATION = (.00005, .0001, .00025, .0005, .001, .0025, .005, .01, .025, .05,
             .1, .25, .5, 1, 2.5, 5, 15, 60, 300, 1800)
_AUDIO = (1, 5, 15, 30, 60, 120, 300, 600, 1800, 3600)
_RATIO = (.025, .05, .1, .25, .5, 1, 2, 4)
_DEFINITIONS = {
    # public name: type, label names, description, histogram buckets
    "log_write_failures_total": ("counter", (), "Log sink failures during setup, write or rotation", ()),
    "log_events_dropped_total": ("counter", (), "Log events dropped when the local queue is full", ()),
    "authentication_attempts_total": ("counter", (), "Explicit OIDC login requests", ()),
    "authentication_failures_total": ("counter", ("error_type",), "Observed sign-in failures", ()),
    "authorization_denied_total": ("counter", ("error_type",), "Denied server-side access checks", ()),
    "session_expirations_total": ("counter", (), "Observed expired sessions", ()),
    "account_state_changes_total": ("counter", ("action",), "Committed local account changes", ()),
    "circuit_state": ("gauge", ("backend",), "Circuit 0 closed, 1 open, 2 half-open", ()),
    "fallbacks_total": ("counter", ("backend",), "Fallback to available retrieval", ()),
    "operations_total": ("counter", ("operation", "status"), "Completed operation scopes", ()),
    "operation_duration_seconds": ("histogram", ("operation", "status"), "Operation wall time", _DURATION),
    "operations_in_progress": ("gauge", ("operation",), "Active scopes in this process", ()),
    "errors_total": ("counter", ("operation", "error_type"), "Operation exceptions", ()),
    "timeouts_total": ("counter", ("operation",), "Operation timeouts", ()),
    "retrieval_duration_seconds": ("histogram", ("backend", "status"), "Retrieval wall time", _DURATION),
    "retrieval_results": ("histogram", ("backend",), "Returned passages", (0, 1, 3, 5, 10, 20, 50)),
    "empty_results_total": ("counter", ("backend",), "Successful searches returning no passages", ()),
    "generation_duration_seconds": ("histogram", ("backend", "status"), "Generation wall time", _DURATION),
    "answers_total": ("counter", ("backend", "status"), "Validated answers by application status", ()),
    "llm_requests_total": ("counter", ("backend", "status"), "Generation HTTP attempts including retries", ()),
    "llm_failures_total": ("counter", ("backend", "error_type"), "Failed generation HTTP attempts", ()),
    "llm_input_tokens_total": ("counter", ("backend",), "Prompt tokens reported by responses", ()),
    "llm_output_tokens_total": ("counter", ("backend",), "Completion tokens reported by responses", ()),
    "audio_duration_seconds": ("histogram", (), "Decoded input duration", _AUDIO),
    "audio_processing_duration_seconds": ("histogram", ("status",), "Audio pipeline wall time", _DURATION),
    "audio_realtime_factor": ("histogram", (), "Successful pipeline seconds per input second", _RATIO),
    "audio_jobs_total": ("counter", ("status",), "Completed audio pipeline attempts", ()),
    "audio_stage_duration_seconds": ("histogram", ("stage", "device", "status"), "Parent wall time per stage attempt", _DURATION),
    "device_fallback_total": ("counter", ("stage",), "CUDA attempts followed by a CPU attempt", ()),
}
_context = ContextVar("rkmmp_operation_id", default=None)


class Registry:
    """Small pull registry with no process, filesystem or request-specific labels."""
    def __init__(self):
        self.lock = RLock()
        self.series = {}

    def add(self, name, labels, value=1):
        kind, _, _, buckets = _DEFINITIONS[name]
        key = (name, labels)
        if kind == "histogram":
            if key not in self.series:
                self.series[key] = [0.0, [0] * (len(buckets) + 1)]
            series = self.series[key]
            series[0] += value
            series[1][bisect_left(buckets, value)] += 1
        else:
            self.series[key] = self.series.get(key, 0) + value

    def render(self):
        def sample(name, labels, value):
            suffix = "{" + ",".join(f'{key}="{item}"' for key, item in labels) + "}" if labels else ""
            return f"rkmmp_{name}{suffix} {value}\n"

        output = []
        with self.lock:
            for name, (kind, keys, help_text, buckets) in _DEFINITIONS.items():
                output.append(f"# HELP rkmmp_{name} {help_text}.\n# TYPE rkmmp_{name} {kind}\n")
                for (metric, values), payload in self.series.items():
                    if metric != name:
                        continue
                    labels = tuple(zip(keys, values, strict=True))
                    if kind != "histogram":
                        output.append(sample(name, labels, payload))
                        continue
                    total = 0
                    for limit, count in zip((*buckets, "+Inf"), payload[1], strict=True):
                        total += count
                        output.append(sample(name + "_bucket", (*labels, ("le", limit)), total))
                    output.append(sample(name + "_count", labels, total))
                    output.append(sample(name + "_sum", labels, payload[0]))
        return "".join(output)


_registry = Registry()
_runtime_lock = RLock()
_log_idle = Condition(_runtime_lock)
_log_inflight = 0
_log = logging.getLogger("rkmmp.operational")
_log.propagate = False
_log.setLevel(logging.DEBUG)
_server = None
_server_port = None
_log_queue = Queue(maxsize=8192)
_log_stop = Event()
_log_thread = None


class NullObservation:
    def results(self, count): pass
    def answer(self, status): pass
    def audio(self, duration): pass


_no_observation = NullObservation()
_NOOP = nullcontext(_no_observation)


def enabled():
    return os.getenv("RKMMP_METRICS", "1") != "0"


def error_type(error):
    # Exception strings, causes and stderr are deliberately never inspected.
    if isinstance(error, (TimeoutError, subprocess.TimeoutExpired)):
        return "timeout"
    cause = error.__cause__
    if isinstance(cause, (TimeoutError, subprocess.TimeoutExpired)) or getattr(cause, "code", None) == "timeout":
        return "timeout"
    code = getattr(error, "code", None)
    if type(code) is str:
        if code in _ERROR:
            return code
        if code == "http_429":
            return "rate_limit"
        if code in {"http_400", "http_401", "http_402", "http_403", "http_404", "http_422"}:
            return "rejected"
        if code.startswith("http_"):
            return "provider"
        if code in {"invalid_json", "finish", "usage", "usage_limit", "secret_in_output"}:
            return "invalid_response"
    if isinstance(error, sqlite3.Error):
        return "database"
    if isinstance(error, ImportError):
        return "dependency"
    if isinstance(error, ValueError):
        return "validation"
    if isinstance(error, OSError):
        return "io"
    return "internal"


def _count_log_failure():
    # Keep the failure path independent of the logger and the queue.
    if enabled():
        with _registry.lock:
            _registry.add("log_write_failures_total", ())


class _PrivateLogHandler(RotatingFileHandler):
    def handleError(self, record):
        # The logging default could print a filesystem exception and path.
        _count_log_failure()


@lru_cache(maxsize=1)
def _handler(directory):
    folder = Path(directory).expanduser()
    if not folder.is_absolute():
        raise ValueError("Log directory must be absolute")
    repo = Path(__file__).resolve().parents[1]
    folder = folder.resolve()
    if folder.is_relative_to(repo):
        raise ValueError("Operational logs must stay outside the source tree")
    folder.mkdir(parents=True, exist_ok=True)
    return _PrivateLogHandler(folder / f"rkmmp-{os.getpid()}.jsonl", maxBytes=2 * 1024 * 1024,
                               backupCount=3, encoding="utf-8", delay=True)


def _write_logs():
    while not _log_stop.is_set() or not _log_queue.empty():
        try:
            directory, event, debug = _log_queue.get(timeout=.1)
        except Empty:
            continue
        try:
            handler = _handler(directory)
            if _log.handlers != [handler]:
                for previous in _log.handlers[:]:
                    _log.removeHandler(previous)
                    previous.close()
                _log.addHandler(handler)
                if debug:
                    diagnostic = dict(event, level="DEBUG", event="log_sink_opened",
                                      duration_ms=None, correlation_id=None)
                    _log.debug(json.dumps(diagnostic, separators=(",", ":"), allow_nan=False))
            _log.log(getattr(logging, event["level"]),
                     json.dumps(event, separators=(",", ":"), allow_nan=False))
        except Exception:
            _count_log_failure()
        finally:
            _log_queue.task_done()


def _stop_logging():
    with _log_idle:
        _log_idle.wait_for(lambda: not _log_inflight, timeout=2)
        _log_stop.set()
    if _log_thread is not None:
        _log_thread.join(timeout=2)


def _log_event(operation, stage, backend, status, failure, elapsed, directory):
    global _log_thread
    try:
        if _log_thread is None:
            with _runtime_lock:
                if _log_thread is None:
                    thread = Thread(target=_write_logs, name="rkmmp-logs", daemon=True)
                    thread.start()
                    _log_thread = thread
                    atexit.register(_stop_logging)
        level = "WARNING" if failure == "timeout" else "ERROR" if failure else "INFO"
        event = dict(timestamp=datetime.now(timezone.utc).isoformat(), level=level,
                     event="operation_finished", component="rkmmp", operation=operation,
                     duration_ms=round(elapsed * 1000, 3), status=status, error_type=failure,
                     correlation_id=_context.get(), stage=stage, backend=backend)
        with _runtime_lock:
            if _log_stop.is_set():
                _count_log_failure()
                return
            _log_queue.put_nowait((directory, event, os.getenv("RKMMP_LOG_LEVEL", "").upper() == "DEBUG"))
    except Full:
        try:
            if enabled():
                with _registry.lock:
                    _registry.add("log_events_dropped_total", ())
        except Exception:
            pass
    except Exception:
        pass


@contextmanager
def correlation(identifier=None):
    """Reuse the operation ID across nested stages and an audio queue worker."""
    value = identifier or _context.get() or uuid4().hex
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{32}", value):
        value = uuid4().hex
    token = _context.set(value)
    try:
        yield value
    finally:
        _context.reset(token)


class Observation:
    def __init__(self):
        self.result_count = None
        self.answer_status = None
        self.audio_duration = None

    def results(self, count):
        if type(count) is int and count >= 0:
            self.result_count = count

    def answer(self, status):
        if type(status) is str and status in _ANSWERS:
            self.answer_status = status

    def audio(self, duration):
        if type(duration) in (float, int) and isfinite(duration) and duration > 0:
            self.audio_duration = duration


def observe(operation, *, backend=None, stage=None, device=None):
    if (operation not in _OPERATION or (backend is not None and backend not in _BACKEND)
            or (stage is not None and (stage not in _STAGE or device not in _DEVICE))):
        return _NOOP
    metrics_on = enabled()
    directory = os.getenv("RKMMP_LOG_DIR")
    if not metrics_on and not directory:
        return _NOOP
    return _observe(operation, backend, stage, device, metrics_on, directory)


@contextmanager
def _observe(operation, backend, stage, device, metrics_on, directory):
    global _log_inflight
    if directory:
        with _log_idle:
            _log_inflight += 1
    metrics = _registry
    tracked = False
    if metrics_on and stage is None:
        try:
            with metrics.lock:
                metrics.add("operations_in_progress", (operation,))
            tracked = True
        except Exception:
            pass
    observation = Observation()
    token = _context.set(uuid4().hex) if directory and _context.get() is None else None
    start = perf_counter()
    failure = None
    try:
        yield observation
    except BaseException as error:
        try:
            failure = error_type(error)
        except Exception:
            failure = "internal"
        raise
    finally:
        elapsed = perf_counter() - start
        status = "success" if failure is None else "timeout" if failure == "timeout" else "error"
        try:
            if metrics_on:
                with metrics.lock:
                    if tracked:
                        metrics.add("operations_in_progress", (operation,), -1)
                    if stage:
                        metrics.add("audio_stage_duration_seconds", (stage, device, status), elapsed)
                        if failure == "timeout":
                            metrics.add("timeouts_total", (operation,))
                    else:
                        _finish(metrics, observation, operation, backend, status, failure, elapsed)
        except Exception:
            pass
        try:
            if directory:
                _log_event(operation, stage, backend, status, failure, elapsed, directory)
        finally:
            if directory:
                with _log_idle:
                    _log_inflight -= 1
                    if not _log_inflight:
                        _log_idle.notify_all()
            if token is not None:
                _context.reset(token)


def _finish(metrics, obs, operation, backend, status, failure, elapsed):
    metrics.add("operations_total", (operation, status))
    metrics.add("operation_duration_seconds", (operation, status), elapsed)
    if failure:
        metrics.add("errors_total", (operation, failure))
        if failure == "timeout":
            metrics.add("timeouts_total", (operation,))
    if operation == "retrieval" and backend:
        metrics.add("retrieval_duration_seconds", (backend, status), elapsed)
        if obs.result_count is not None and status == "success":
            metrics.add("retrieval_results", (backend,), obs.result_count)
            if not obs.result_count:
                metrics.add("empty_results_total", (backend,))
    elif operation == "generation" and backend:
        metrics.add("generation_duration_seconds", (backend, status), elapsed)
        if obs.answer_status and status == "success":
            metrics.add("answers_total", (backend, obs.answer_status))
    elif operation == "audio":
        metrics.add("audio_jobs_total", (status,))
        metrics.add("audio_processing_duration_seconds", (status,), elapsed)
        if obs.audio_duration is not None:
            metrics.add("audio_duration_seconds", (), obs.audio_duration)
            if status == "success":
                metrics.add("audio_realtime_factor", (), elapsed / obs.audio_duration)


def observe_retrieval(backend):
    return observe("retrieval", backend=backend)


def llm_attempt(backend, failure, usage=None):
    """Call once per physical generation attempt, including attempts with no response."""
    if backend not in {"deepseek", "local"} or not enabled():
        return
    try:
        with _registry.lock:
            status = "error" if failure else "success"
            _registry.add("llm_requests_total", (backend, status))
            if failure:
                error = failure if failure in _ERROR else "provider"
                _registry.add("llm_failures_total", (backend, error))
            if (isinstance(usage, tuple) and len(usage) == 2
                    and all(type(value) is int and 0 <= value <= 10_000_000 for value in usage)):
                _registry.add("llm_input_tokens_total", (backend,), usage[0])
                _registry.add("llm_output_tokens_total", (backend,), usage[1])
    except Exception:
        pass


def device_fallback(stage):
    if stage in _STAGE and enabled():
        try:
            with _registry.lock:
                _registry.add("device_fallback_total", (stage,))
        except Exception:
            pass


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        try:
            if self.path == "/live":
                payload, status, media = b'{"status":"healthy"}',200,"application/json"
            elif self.path == "/ready" and self.server.health is not None:
                ready = self.server.health()
                payload, status, media = (json.dumps(ready).encode(),
                                          503 if ready["status"]=="unavailable" else 200,
                                          "application/json")
            elif self.path == "/metrics" and enabled():
                local = _registry.render()
                dynamic = self.server.metrics() if self.server.metrics is not None else ""
                payload,status,media = (local+dynamic).encode("utf-8"),200,"text/plain; version=0.0.4; charset=utf-8"
            else:
                self.send_error(404)
                return
        except Exception:
            self.send_error(503)
            return
        self.send_response(status)
        self.send_header("Content-Type",media)
        self.send_header("Content-Length",str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def start_metrics_server(*, metrics=None, health=None):
    """Optional one-per-process endpoint. No listener unless a port is configured."""
    global _server, _server_port
    if not enabled() and health is None:
        return None
    value = os.getenv("RKMMP_METRICS_PORT")
    if not value:
        return None
    with _runtime_lock:
        if _server is not None:
            return _server.server_address
        if value == _server_port:
            return None
        _server_port = value
        try:
            port = int(value)
            if not 1 <= port <= 65535:
                return None
            address = "0.0.0.0" if os.getenv("RKMMP_METRICS_INTERNAL")=="1" else "127.0.0.1"
            server = ThreadingHTTPServer((address, port), _Handler)
            server.health, server.metrics = health, metrics
            try:
                Thread(target=server.serve_forever, name="rkmmp-metrics", daemon=True).start()
            except Exception:
                server.server_close()
                return None
            _server = server
        except (ValueError, OSError):
            return None
        return _server.server_address


_SECURITY_REASONS = frozenset(("anonymous", "bootstrap", "configuration", "disabled", "expired",
                               "forbidden", "invalid_identity", "last_admin", "provider", "role",
                               "storage", "unknown"))


def security_event(event, category=None):
    if not enabled():
        return
    if event == "denied" and category in _SECURITY_REASONS:
        name, labels = "authorization_denied_total", (category,)
    elif event == "authentication_failure" and category in _SECURITY_REASONS:
        name, labels = "authentication_failures_total", (category,)
    elif event == "account" and category in {"bootstrap", "create", "update"}:
        name, labels = "account_state_changes_total", (category,)
    elif event == "login":
        name, labels = "authentication_attempts_total", ()
    elif event == "expiration":
        name, labels = "session_expirations_total", ()
    else:
        return
    try:
        with _registry.lock:
            _registry.add(name, labels)
    except Exception:
        pass


def circuit_state(backend, value):
    if enabled() and backend in {"deepseek","local"} and value in (0,1,2):
        try:
            with _registry.lock:
                _registry.series["circuit_state",(backend,)]=value
        except Exception:
            return


def retrieval_fallback(backend):
    if enabled() and backend in _BACKEND:
        try:
            with _registry.lock:
                _registry.add("fallbacks_total",(backend,))
        except Exception:
            return
