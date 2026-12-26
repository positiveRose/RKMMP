"""Native single-host supervisor. Only its retained child handles can be stopped."""
import argparse
from contextlib import ExitStack
import ctypes
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import subprocess
from src.child_environment import child_environment, powershell
import sys
from time import monotonic, sleep
import tomllib
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler
from uuid import uuid4

from src.access import Accounts, issuer_url, private_path, private_root
from src.audio_checkpoint import process_lock, write_atomic
from src.audio_jobs import AudioQueue, Limits
from src.storage_space import DEFAULT_RESERVE, MIB, Requirement, check_space, system_warning
from src.audio_processor import ffmpeg_path

ROOT = Path(__file__).resolve().parents[1]
PORTS = dict(audio=8501, rag=8502, audio_metrics=9464, rag_metrics=9465, worker=9466,
             prometheus=9090, grafana=3000)
CLIENT = build_opener(ProxyHandler({}))
SERVICE_READY_SECONDS = 35
GRAFANA_READY_SECONDS = 180
GRAFANA_MAX_SECONDS = 300
# A completed migration can precede the HTTP listener by over a minute.
GRAFANA_POST_MIGRATION_SECONDS = 90
GROUP_READY_SECONDS = 4 * SERVICE_READY_SECONDS + GRAFANA_MAX_SECONDS + 40


def fingerprint(pid):
    """Match the process ID and kernel creation timestamp, even after PID reuse."""
    if type(pid) is not int or pid < 1:
        return None
    if os.name != "nt":
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
        except (OSError, IndexError):
            return None
    from ctypes import wintypes

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    api.OpenProcess.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    api.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    times = [wintypes.FILETIME() for _ in range(4)]
    api.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    handle = api.OpenProcess(0x101000, False, pid)
    if not handle:
        return None
    try:
        if api.WaitForSingleObject(handle, 0) != 258:
            return None
        if api.GetProcessTimes(handle, *(ctypes.byref(item) for item in times)):
            return str((times[0].dwHighDateTime << 32) + times[0].dwLowDateTime)
        return None
    finally:
        api.CloseHandle(handle)


def read_state(runtime):
    try:
        item = json.loads(private_path(runtime / "state.json").read_text(encoding="utf-8"))
        return item if type(item) is dict else {}
    except (OSError, ValueError):
        return {}


def active(record):
    identity = record.get("created")
    return bool(identity and fingerprint(record.get("pid")) == identity)


def endpoint(port, path):
    with CLIENT.open(f"http://127.0.0.1:{port}{path}", timeout=1.5) as response:
        return response.read(64 * 1024)


def reachable(port, path):
    try:
        body = endpoint(port, path)
        if path == "/api/health":
            response = json.loads(body)
            return isinstance(response, dict) and response.get("database") == "ok"
        return bool(body)
    except (OSError, ValueError):
        return False


def web_readiness(port, *, metrics=True):
    try:
        state = json.loads(endpoint(port, "/ready")).get("status")
        if state in {"healthy", "degraded"} and (not metrics or endpoint(port, "/metrics")):
            return state
    except (OSError, ValueError, AttributeError):
        pass
    return "unavailable"


def migration_progress(log, offset):
    """Only count completed migrations written by this startup, never old log lines."""
    try:
        with log.open("rb") as stream:
            end = stream.seek(0, os.SEEK_END)
            if end <= offset:
                return offset, False
            stream.seek(max(offset, end - 65536))
            block = stream.read(65536)
    except OSError:
        return offset, False
    done = any(line.startswith((b"logger=migrator ", b"logger=resource-migrator ")) and
               b'msg="Migration successfully executed"' in line for line in block.splitlines())
    return end, done


def require_ports(ports):
    for name, port in ports.items():
        try:
            with socket.socket() as check:
                if os.name == "nt":
                    check.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                check.bind(("127.0.0.1", port))
        except OSError:
            raise RuntimeError(f"Port {port} for {name} is unavailable") from None


def local_disk(runtime, accounts=None):
    temporary = private_path(runtime / "tmp")
    temporary.mkdir(exist_ok=True)
    targets = [Requirement(runtime, DEFAULT_RESERVE), Requirement(temporary, DEFAULT_RESERVE)]
    if accounts:
        targets.append(Requirement(accounts, Limits.from_env().reserve_mib * MIB))
    check_space(*targets)


def storage_warning(path):
    """Report broad allow entries without claiming to compute effective Windows rights."""
    if os.name != "nt":
        return None
    script = (
        "$ErrorActionPreference='Stop';"
        "$acl=Get-Acl -LiteralPath $env:RKMMP_ACL_TARGET;"
        "$rules=$acl.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier]);"
        "foreach($r in $rules){if($r.AccessControlType -eq 'Allow' -and "
        "$r.IdentityReference.Value -in @('S-1-1-0','S-1-5-11','S-1-5-32-545') -and "
        "([int]$r.FileSystemRights -band 7)){exit 3}};exit 0"
    )
    try:
        result = subprocess.run([powershell(), "-NoProfile", "-NonInteractive", "-Command", script],
                                env=dict(child_environment("acl"), RKMMP_ACL_TARGET=str(path)), timeout=10,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return "Storage ACL could not be verified"
    if result.returncode == 3:
        return "Storage ACL grants broad access. Check operator and service permissions before using private data"
    if result.returncode:
        return "Storage ACL could not be verified"
    return None


def model_presence(env):
    cache = Path(env["HF_HUB_CACHE"])
    def cached(slug, filename):
        snapshots=cache/slug/"snapshots"
        return snapshots.is_dir() and any((entry/filename).is_file()
                                          for entry in snapshots.iterdir() if entry.is_dir())
    return {"whisper_small_cache":cached("models--Systran--faster-whisper-small","model.bin"),
            "community_1_cache":cached("models--pyannote--speaker-diarization-community-1","config.yaml")}


def contain_native_processes():
    """Keep the Windows process tree owned through the supervisor lifetime."""
    if os.name != "nt":
        return None

    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("process_time", ctypes.c_longlong),
            ("job_time", ctypes.c_longlong),
            ("flags", wintypes.DWORD),
            ("minimum_working_set", ctypes.c_size_t),
            ("maximum_working_set", ctypes.c_size_t),
            ("active_process_limit", wintypes.DWORD),
            ("affinity", ctypes.c_size_t),
            ("priority", wintypes.DWORD),
            ("scheduling", wintypes.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("basic", BasicLimits),
            ("io_counters", ctypes.c_ulonglong * 6),
            ("process_memory", ctypes.c_size_t),
            ("job_memory", ctypes.c_size_t),
            ("peak_process_memory", ctypes.c_size_t),
            ("peak_job_memory", ctypes.c_size_t),
        ]

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    api.CreateJobObjectW.restype = wintypes.HANDLE
    api.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    api.GetCurrentProcess.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    job = api.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (api.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            and api.AssignProcessToJobObject(job, api.GetCurrentProcess())):
        error = ctypes.get_last_error()
        api.CloseHandle(job)
        raise ctypes.WinError(error)
    # This non-inheritable handle belongs to the supervisor and closes on its exit.
    return job


def check_secrets(path, port):
    if path is None:
        raise RuntimeError("Supply the OIDC TOML for each application")
    path = private_path(path.absolute())
    if path.is_relative_to(ROOT):
        raise RuntimeError("Use OIDC configuration outside the repository")
    with path.open("rb") as source:
        auth = tomllib.load(source).get("auth", {})
    redirect = auth.get("redirect_uri")
    from urllib.parse import urlsplit
    if (not issuer_url(redirect) or not urlsplit(redirect).path.endswith("/oauth2callback")
            or not issuer_url(auth.get("server_metadata_url"))
            or len(auth.get("cookie_secret", "")) < 32 or auth.get("expose_tokens")
            or auth.get("client_kwargs") or not auth.get("client_id") or not auth.get("client_secret")):
        raise RuntimeError(f"OIDC configuration for application port {port} is incomplete")
    return path, urlsplit(redirect).hostname


def prepare_apps(args, runtime, ports):
    if args.profile == "monitoring":
        return []
    import streamlit
    if streamlit.__version__ != "1.67.0":
        raise RuntimeError("Install the declared Streamlit version")
    demo = args.profile == "demo"
    if demo:
        if args.auth_root is not None:
            raise RuntimeError("Demo always uses its own synthetic root")
        home = runtime / "demo-accounts"
        accounts = Accounts(home, initialize=True)
        with accounts.connection() as db:
            empty = db.execute("SELECT COUNT(*) FROM users").fetchone() == (0,)
        if empty:
            accounts.bootstrap("https://demo.invalid", "synthetic-operator")
        AudioQueue(accounts).initialize()
        configs = dict(audio=None, rag=None)
    else:
        from src.streamlit_auth import oidc_transport_available
        if not oidc_transport_available():
            raise RuntimeError("Streamlit OIDC requires Authlib and httpx; install requirements-oidc.txt")
        if args.auth_root is None or not issuer_url(os.getenv("RKMMP_OIDC_ISSUER")):
            raise RuntimeError("Set the private account root and HTTPS OIDC issuer")
        home = private_root(args.auth_root.absolute())
        if home.is_relative_to(runtime) or runtime.is_relative_to(home):
            raise RuntimeError("Use disjoint private and runtime directories")
        AudioQueue(Accounts(home)).ready()
        audio, audio_host = check_secrets(args.audio_secrets, ports["audio"])
        rag, rag_host = check_secrets(args.rag_secrets, ports["rag"])
        if audio_host == rag_host:
            raise RuntimeError("Use distinct callback hostnames to isolate the two identity cookies")
        configs = dict(audio=audio, rag=rag)
    ffmpeg_path()
    env = dict(RKMMP_AUTH_ROOT=str(home), RKMMP_AUTH_MODE="demo" if demo else "oidc",
               RKMMP_METRICS_INTERNAL="0", STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
               RKMMP_LOG_DIR=str(runtime / "logs"),
               RKMMP_STORAGE=os.getenv("RKMMP_STORAGE") or str(runtime / "storage"))
    cache = runtime / "cache"
    env["HF_HOME"] = os.environ.get("HF_HOME") or str(cache / "huggingface")
    env["HF_HUB_CACHE"] = (os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
                           or str(Path(env["HF_HOME"]) / "hub"))
    env["HUGGINGFACE_HUB_CACHE"] = env["HF_HUB_CACHE"]
    env["TORCH_HOME"] = os.environ.get("TORCH_HOME") or str(cache / "torch")
    if demo:
        env.update(DEEPSEEK_API_KEY="", RKMMP_RAG_PROVIDER="local", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    entries = []
    worker = [sys.executable, "-B", "-m", "src.job_worker", "--export-queue"]
    if args.cpu_only:
        worker.append("--cpu-only")
        env["RKMMP_AUDIO_CPU_ONLY"] = "1"
    entries.append(("worker", worker, env | {"RKMMP_METRICS_PORT": str(ports["worker"])},
                    (ports["worker"], "/ready")))
    for name in ("audio", "rag"):
        command = [sys.executable, "-B", "-m", "src.web_service", name, "--server.address=127.0.0.1",
                   f"--server.port={ports[name]}", "--server.headless=true"]
        secrets_file = configs[name]
        if secrets_file is not None:
            command.append(f"--secrets.files={secrets_file}")
        entries.append((name, command, env | {"RKMMP_METRICS_PORT": str(ports[name + "_metrics"])},
                        (ports[name], "/_stcore/health")))
    return entries


def publish(runtime, state):
    # Unique paths avoid collisions with another command reading status.
    pending = runtime / ("state-" + uuid4().hex + ".tmp")
    pending.write_text(json.dumps(state), encoding="utf-8")
    try:
        for i in range(5):
            try:
                pending.replace(runtime / "state.json")
                break
            except PermissionError:
                if i == 4:
                    raise
                sleep(.1)
    finally:
        pending.unlink(missing_ok=True)


class Managed:
    def __init__(self, runtime, state, files):
        self.runtime, self.state, self.files = runtime, state, files
        self.children = {}
        self.flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def launch(self, name, command, variables, check, cwd=None):
        stop = self.runtime / (self.state["token"] + ".stop")
        if stop.is_file():
            raise InterruptedError("Startup stopped")
        output = self.files.enter_context((self.runtime / "logs" / (name + ".log")).open("wb"))
        env = dict(child_environment(name), TEMP=str(self.runtime / "tmp"),
                   TMP=str(self.runtime / "tmp"), TMPDIR=str(self.runtime / "tmp"),
                   PYTHONDONTWRITEBYTECODE="1")
        env.update(variables)
        if name in {"worker", "audio", "rag"}:
            cache = self.runtime / "cache"
            for key, directory in (("CUDA_CACHE_PATH", "cuda"), ("TRITON_CACHE_DIR", "triton"),
                                   ("TORCHINDUCTOR_CACHE_DIR", "inductor")):
                env.setdefault(key, str(cache / directory))
        if name in {"audio", "rag"}:
            env["RKMMP_WEB_STOP_FILE"] = str(self.runtime / (self.state["token"] + "." + name + "-stop"))
            self.state.setdefault("web_metrics", {})[name] = int(env["RKMMP_METRICS_PORT"])
            self.state["metrics_enabled"] = env.get("RKMMP_METRICS") != "0"
        migration_log = None
        offset = 0
        if name == "grafana":
            migration_log = private_path(self.runtime / "grafana" / "logs" / "grafana.log")
            if migration_log.is_file():
                offset = migration_log.stat().st_size
        child = subprocess.Popen(command, cwd=cwd or ROOT, env=env, stdin=subprocess.DEVNULL,
                                 stdout=output, stderr=subprocess.STDOUT, creationflags=self.flags)
        self.children[name] = child
        self.state["services"][name] = dict(pid=child.pid, created=fingerprint(child.pid),
                                            port=check[0], probe=check[1])
        publish(self.runtime, self.state)
        # A fresh Grafana database runs many synchronous migrations before /api/health is served.
        started = monotonic()
        limit = started + (GRAFANA_READY_SECONDS if name == "grafana" else SERVICE_READY_SECONDS)
        last_commit = None
        next_check = started
        next_probe = started
        healthy = False
        while monotonic() < limit and child.poll() is None:
            if stop.is_file():
                raise InterruptedError("Startup stopped")
            if monotonic() >= next_probe and reachable(*check):
                if name != "grafana":
                    if name in {"audio", "rag"}:
                        status = web_readiness(self.state["web_metrics"][name], metrics=self.state["metrics_enabled"])
                        if status != "healthy":
                            self.state["warnings"].append(f"{name}: exporter {status}")
                    return
                healthy = True
                from src.windows_monitoring_check import grafana_provisioned
                try:
                    prom = self.state["services"].get("prometheus")
                    grafana_provisioned(self.runtime, check[0], deadline=limit,
                                        prometheus_port=prom["port"] if prom else None)
                except HTTPError as error:
                    if error.code in (401, 403):
                        # Operators can rotate the bootstrap password after installation.
                        # Keep the UI available, but explicitly flag unverified provisioning.
                        self.state["warnings"].append("Grafana: provisioning unverified, check the UI with current credentials")
                        return
                except (OSError, ValueError, KeyError, TypeError):
                    pass
                else:
                    if monotonic() < limit and child.poll() is None:
                        return
                next_probe = monotonic() + 2
            now = monotonic()
            if migration_log is not None and now >= next_check:
                offset, committed = migration_progress(migration_log, offset)
                if committed:
                    last_commit = now
                next_check = now + 2
                if last_commit is not None:
                    limit = min(started + GRAFANA_MAX_SECONDS,
                                max(limit, last_commit + GRAFANA_POST_MIGRATION_SECONDS))
            sleep(.25)
        if child.poll() is not None:
            raise RuntimeError(f"{name} exited before readiness")
        if healthy:
            raise RuntimeError("Grafana database responded but provisioning was not ready in time")
        if last_commit is not None:
            raise RuntimeError("Grafana migrations progressed but database health was not ready in time")
        raise RuntimeError(f"{name} did not become ready; see its local log")

    def stop(self, names=None):
        names = list(reversed(tuple(self.children))) if names is None else names
        for name in names:
            child = self.children.get(name)
            if child is None or child.poll() is not None:
                continue
            if name == "worker":
                write_atomic(self.runtime / (self.state["token"] + ".worker-stop"), b"stop")
                try:
                    child.wait(10)
                except subprocess.TimeoutExpired:
                    pass
            if name in {"audio", "rag"}:
                write_atomic(self.runtime / (self.state["token"] + "." + name + "-stop"), b"stop")
                try:
                    child.wait(7)
                except subprocess.TimeoutExpired:
                    pass
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(6)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(5)


def supervise(args, runtime, token):
    from src.windows_monitoring import monitor_services, PrivateAclError
    with process_lock(runtime / "supervisor.lock"), ExitStack() as files:
        state = dict(pid=os.getpid(), created=fingerprint(os.getpid()), token=token,
                     phase="starting", profile=args.profile, services={}, warnings=[])
        if not state["created"]:
            raise RuntimeError("Unable to identify supervisor process")
        publish(runtime, state)
        managed = Managed(runtime, state, files)
        request = runtime / (token + ".stop")
        try:
            state["process_containment"] = bool(contain_native_processes())
            local_disk(runtime, args.auth_root)
            if warning := system_warning():
                state["system_warning"] = warning
            for name in ("logs", "tmp"):
                private_path(runtime / name).mkdir(exist_ok=True)
            ports = {name: port + args.offset for name, port in PORTS.items()}
            if not all(1024 <= value <= 65535 for value in ports.values()):
                raise RuntimeError("Invalid port offset")
            if args.profile in {"apps","full"} and args.auth_root is not None:
                protected=private_root(args.auth_root.absolute())
                if not protected.is_dir():
                    raise RuntimeError("Initialize the protected account directory and queue first")
                for folder in (protected, runtime):
                    warning = storage_warning(folder)
                    if warning and warning not in state["warnings"]:
                        state["warnings"].append(warning)
                files.enter_context(process_lock(protected / "native-stand.lock"))
            apps = prepare_apps(args, runtime, ports)
            if apps:
                state["models"] = model_presence(apps[0][2])
                if not all(state["models"].values()):
                    state["warnings"].append("Default audio model caches were not confirmed")
                require_ports({n:p for n,p in ports.items() if n not in {"prometheus","grafana"}})
            for name, command, env, check in apps:
                if name == "worker":
                    env["RKMMP_WORKER_STOP_FILE"] = str(runtime / (token + ".worker-stop"))
                managed.launch(name, command, env, check)
            if args.profile in {"full", "monitoring"} or args.with_monitoring:
                for name in ("prometheus", "grafana"):
                    try:
                        require_ports({name: ports[name]})
                        monitor = monitor_services(args.monitoring_root, runtime, ports, name)
                        managed.launch(*monitor)
                    except InterruptedError:
                        raise
                    except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
                        reason=str(error) if isinstance(error,(RuntimeError, PrivateAclError)) else type(error).__name__
                        state["warnings"].append(f"{name}: {reason}; see local configuration/log")
                        managed.stop([name])
            if not any(child.poll() is None for child in managed.children.values()):
                raise RuntimeError("No requested component could start")
            state["phase"] = "ready"
            publish(runtime, state)
            while not request.is_file():
                if not any(child.poll() is None for child in managed.children.values()):
                    break
                sleep(.5)
        except InterruptedError:
            pass
        except (OSError, ValueError, RuntimeError, ImportError, sqlite3.Error, subprocess.SubprocessError) as error:
            state["phase"], state["error"] = "failed", str(error) if isinstance(error,RuntimeError) else type(error).__name__
        finally:
            managed.stop()
            if state["phase"] != "failed":
                state["phase"] = "stopped"
            publish(runtime, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start","status","stop","supervise"))
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--profile", default="demo", choices=("apps","monitoring","demo","full"))
    parser.add_argument("--auth-root", type=Path)
    parser.add_argument("--audio-secrets", type=Path)
    parser.add_argument("--rag-secrets", type=Path)
    parser.add_argument("--monitoring-root", type=Path)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--with-monitoring", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--token", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()
    runtime = private_root(args.runtime.absolute())
    runtime.mkdir(parents=True, mode=0o700, exist_ok=True)
    if args.action == "supervise":
        from src.access import ID
        if not ID.fullmatch(args.token):
            parser.error("Invalid run token")
        supervise(args, runtime, args.token)
        return
    state = read_state(runtime)
    if args.action == "status":
        report = {"phase": state.get("phase","stopped"), "supervisor_active": active(state),
                  "system_warning": state.get("system_warning"),
                  "warnings": state.get("warnings",[]), "error":state.get("error"),
                  "models": state.get("models", {}), "services": {},
                  "process_containment": state.get("process_containment", False)}
        for name, item in state.get("services",{}).items():
            owned = active(item)
            ready = bool(owned and reachable(item["port"], item["probe"]))
            report["services"][name] = dict(active=owned, ready=ready)
            if name in {"audio", "rag"}:
                port = state.get("web_metrics", {}).get(name)
                status = web_readiness(port, metrics=state.get("metrics_enabled", True)) if ready and port else "unavailable"
                report["services"][name].update(web_ready=ready, exporter=status, ready=status == "healthy")
        print(json.dumps(report))
        return
    if args.action == "stop":
        if active(state):
            from src.access import ID
            if not ID.fullmatch(state["token"]):
                raise RuntimeError("Invalid recorded run token")
            request = private_path(runtime / (state["token"] + ".stop"))
            request.touch(exist_ok=True)
            limit = monotonic()+60
            while active(state) and monotonic()<limit:
                sleep(.25)
            if active(state):
                raise RuntimeError("Supervisor is still stopping; no unrelated process was signalled")
        print("Stopped")
        return
    if active(state):
        print("Already running")
        return
    local_disk(runtime, args.auth_root)
    token=uuid4().hex
    # Hold a launch lock across spawn so two callers cannot both create a supervisor.
    with process_lock(runtime / "launch.lock"):
        if active(read_state(runtime)):
            print("Already running")
            return
        command=[sys.executable,"-B","-m","src.windows_stand","supervise",*sys.argv[2:],"--token",token]
        temporary = private_path(runtime / "tmp")
        supervisor_env = child_environment("supervisor")
        supervisor_env.update(TMP=str(temporary), TEMP=str(temporary), TMPDIR=str(temporary))
        with (runtime/"supervisor.log").open("wb") as out:
            subprocess.Popen(command,cwd=ROOT,env=supervisor_env,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                             creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        until=monotonic()+GROUP_READY_SECONDS
        while monotonic()<until:
            observed=read_state(runtime)
            if observed.get("token")==token:
                if observed["phase"]=="ready":
                    if observed.get("system_warning"):
                        print(observed["system_warning"])
                    print("Started")
                    return
                if observed["phase"]=="failed":
                    raise RuntimeError(observed.get("error","Startup failed"))
                if observed["phase"]=="stopped":
                    raise RuntimeError("Startup stopped")
            sleep(.25)
        raise RuntimeError("Startup has not completed; use status to inspect")


if __name__ == "__main__":
    try:
        main()
    except (OSError,ValueError,RuntimeError) as error:
        print(str(error) if isinstance(error,RuntimeError) else type(error).__name__,file=sys.stderr)
        raise SystemExit(1) from None
