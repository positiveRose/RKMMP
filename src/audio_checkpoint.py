"""Fenced, content-checked checkpoints and bounded subprocesses for one audio attempt."""
from contextlib import contextmanager, suppress
from hashlib import file_digest, sha256
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
from time import monotonic, sleep

from src.access import private_path
from src.audio_jobs import LeaseLost, sync_directory
from src.audio_processor import MEDIA_TIMELINE_REVISION

FORMATS = ("txt", "docx", "json")
MAX_SESSION_EXPORT = 24 * 1024**2
FORMAT_VERSION = 1
_MODEL_PACKAGES = ("faster-whisper", "pyannote.audio", "ctranslate2", "torch")
_STAGES = {"prepare":5, "diarization":15, "transcription":50, "alignment":85, "export":95}


def checksum(path):
    with private_path(path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def write_atomic(path, data):
    pending = path.with_suffix(".pending")
    try:
        with pending.open("xb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        pending.replace(path)
        sync_directory(path.parent)
    finally:
        pending.unlink(missing_ok=True)


@contextmanager
def process_lock(path, timeout=0):
    """The protected child holds the OS lock until its inference process exits."""
    with private_path(path).open("a+b") as lock:
        finish = monotonic()+timeout
        if os.name == "nt":
            import msvcrt

            def lock_now():
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def lock_now():
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                lock_now()
                break
            except OSError:
                if monotonic() >= finish:
                    raise TimeoutError("Execution slot unavailable") from None
                sleep(.1)
        yield


def artifact_files(queue, job, generation, folder):
    if (type(folder) is not str or len(folder)>180 or folder in {"",".",".."}
            or folder[-1:] in {" ","."} or any(token in folder for token in ("/","\\",":"))):
        raise ValueError("Invalid artifact reference")
    root = queue.attempt_root(job,generation) / "output" / folder
    return {ext:private_path(root / f"transcript.{ext}") for ext in FORMATS}


class Execution:
    def __init__(self, queue, job, interrupted):
        self.queue = queue
        self.job = job
        self.interrupted = interrupted
        self.root = queue.attempt_root(job)
        self.root.mkdir(parents=True, mode=0o700, exist_ok=False)
        self.output = self.root / "output"
        self.output.mkdir()
        self.gpu_lock = private_path(queue.accounts.root / "audio-gpu.lock")
        self.deadline = monotonic()+queue.limits.deadline
        self.stage_deadline = self.deadline
        self.entries = {stage:(generation,digest) for stage,generation,digest in queue.checkpoints(job)}
        versions = {}
        for package in _MODEL_PACKAGES:
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        self.context = dict(version=FORMAT_VERSION, owner=job.owner, job=job.id, input=job.digest,
                            settings=job.settings, duration_limit=job.duration_limit, versions=versions)
        if job.suffix in (".mp4", ".mkv"):
            self.context["media_timeline_revision"] = MEDIA_TIMELINE_REVISION
        settings = json.loads(job.settings)
        if any(settings.get(k) for k in ("noise_reduction", "normalize_volume", "remove_hum")):
            self.context["enhancement_revision"] = 1
        self.parent = ""
        self.reused = []
        self.export_reference = None

    def check(self):
        if self.interrupted.is_set():
            raise LeaseLost()
        if monotonic()>=min(self.deadline,self.stage_deadline):
            raise TimeoutError("Processing deadline exceeded")

    def run(self, command, *, timeout, capture_output=False, check=False, **kwargs):
        self.check()
        finish = min(monotonic()+timeout, self.deadline, self.stage_deadline)
        # Stage output is on disk; never accumulate untrusted diagnostic output.
        with subprocess.Popen(command, stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL, **kwargs) as child:
            try:
                while True:
                    self.check()
                    left = finish-monotonic()
                    if left<=0:
                        raise subprocess.TimeoutExpired(command,timeout)
                    try:
                        out,err=child.communicate(timeout=min(.5,left))
                    except subprocess.TimeoutExpired:
                        continue
                    break
            finally:
                if child.poll() is None:
                    with suppress(ProcessLookupError):
                        child.kill()
                    child.communicate()
            result=subprocess.CompletedProcess(command,child.returncode,out,err)
            if check:
                result.check_returncode()
            return result

    def _begin(self, name):
        self.check()
        self.stage_deadline = min(self.deadline,monotonic()+self.queue.limits.stage_timeout)
        self.queue.progress(self.job,name,_STAGES[name])

    def _read(self, name):
        if name not in self.entries:
            return None
        generation, digest = self.entries[name]
        try:
            path = private_path(self.queue.attempt_root(self.job,generation) / (name+".json"))
            data = path.read_bytes()
            if sha256(data).hexdigest()!=digest:
                return None
            value = json.loads(data)
            if value["context"]!=self.context or value["stage"]!=name or value["parent"]!=self.parent:
                return None
            return generation, value["value"], digest
        except (OSError,ValueError,TypeError,KeyError):
            return None

    def _publish(self, name, value):
        self.check()
        data = json.dumps(dict(context=self.context,stage=name,parent=self.parent,value=value),
                          ensure_ascii=False,allow_nan=False).encode()
        digest = sha256(data).hexdigest()
        write_atomic(self.root / (name+".json"),data)
        self.queue.checkpoint(self.job,name,digest)
        self.parent = digest

    def stage(self, name, function, *, validate=None):
        self._begin(name)
        saved = self._read(name)
        if (saved is not None and type(saved[1]) is dict
                and (validate is None or validate(saved[1]))):
            _, value, self.parent = saved
            self.reused.append(name)
            return value
        value = function()
        if validate is not None and not validate(value):
            raise ValueError("Invalid stage output")
        self._publish(name,value)
        return value

    def pcm(self, function):
        self._begin("prepare")
        saved = self._read("prepare")
        if saved:
            generation, value,digest = saved
            audio = self.queue.attempt_root(self.job,generation) / "prepared.wav"
            try:
                original_ok = ("original_digest" not in value or
                               checksum(audio.with_name("original.wav")) == value["original_digest"])
                if (original_ok and checksum(audio)==value["digest"] and
                        0 < value["duration"] <= self.job.duration_limit):
                    self.parent = digest
                    self.reused.append("prepare")
                    return audio,value["duration"]
            except (OSError,TypeError,KeyError):
                pass
        audio,duration = function()
        frozen = self.root / "prepared.wav"
        with audio.open("rb+") as file:
            os.fsync(file.fileno())
        audio.replace(frozen)
        value = {"digest": checksum(frozen), "duration": duration}
        # Matroska playback needs an unfiltered browser-compatible track.
        if self.job.suffix == ".mkv" and "enhancement_revision" in self.context:
            original = audio.with_name("original.wav")
            with original.open("rb+") as file:
                os.fsync(file.fileno())
            original.replace(self.root / "original.wav")
            value["original_digest"] = checksum(self.root / "original.wav")
        sync_directory(self.root)
        self._publish("prepare", value)
        return frozen,duration

    def export(self, function):
        self._begin("export")
        saved = self._read("export")
        if saved:
            generation,value,digest = saved
            try:
                paths = artifact_files(self.queue,self.job,generation,value["folder"])
                if all(path.stat().st_size <= MAX_SESSION_EXPORT and
                       checksum(path)==value["digests"][ext] for ext,path in paths.items()):
                    self.parent = digest
                    self.reused.append("export")
                    self.export_reference = (generation,value["folder"])
                    return paths
            except (OSError,ValueError,TypeError,KeyError):
                pass
        paths = function()
        folder = paths["json"].parent.name
        checked = artifact_files(self.queue,self.job,self.job.generation,folder)
        if paths != checked:
            raise ValueError("Export path mismatch")
        if any(path.stat().st_size > MAX_SESSION_EXPORT for path in checked.values()):
            raise ValueError("Export exceeds the web delivery limit")
        for path in checked.values():
            with path.open("rb+") as file:
                os.fsync(file.fileno())
        sync_directory(checked["json"].parent)
        sync_directory(self.output)
        self._publish("export",{"folder":folder,"digests":{ext:checksum(path) for ext,path in checked.items()}})
        self.export_reference = (self.job.generation,folder)
        return checked
