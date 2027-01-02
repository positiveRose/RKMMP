"""Run an audio worker as a separate foreground process."""
import argparse
from dataclasses import replace
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import sqlite3
from threading import Event, Thread
from time import monotonic
from uuid import uuid4

from config import Settings
from src.access import Accounts, Denied, private_path
from src.audio_checkpoint import Execution, checksum
from src.audio_jobs import AudioQueue, JobRejected, LeaseLost
from src.health import readiness, queue_metrics
from src.observability import correlation, start_metrics_server
from src.pipeline import process_recording


class Worker:
    def __init__(self, queue, *, stop=None, processor=process_recording, cpu_only=False):
        self.queue = queue
        self.stop = stop or Event()
        self.id = uuid4().hex
        self.processor = processor
        self.cpu_only = cpu_only

    def _heartbeat(self, job, finished, interrupted):
        interval = min(5, self.queue.limits.lease / 3)
        expiry = monotonic()+self.queue.limits.lease
        while not finished.wait(min(interval,.5) if self.stop.is_set() else interval):
            if self.stop.is_set():
                interrupted.set()
                return
            try:
                self.queue.renew(job)
                self.queue.beat(self.id)
            except (LeaseLost,Denied):
                interrupted.set()
                return
            except (sqlite3.Error,OSError):
                if monotonic()+interval>=expiry:
                    interrupted.set()
                    return
            else:
                expiry = monotonic()+self.queue.limits.lease

    def run_one(self):
        if self.stop.is_set():
            return False
        self.queue.beat(self.id)
        job = self.queue.claim(self.id, cpu_only=self.cpu_only)
        if job is None:
            return False
        finished,interrupted=Event(),Event()
        thread=Thread(target=self._heartbeat,args=(job,finished,interrupted),daemon=True)
        thread.start()
        try:
            with correlation(job.id):
                source=self.queue.input_file(job)
                self.queue.check_storage()
                if checksum(source)!=job.digest:
                    raise ValueError("Source checksum differs")
                settings=Settings(**json.loads(job.settings))
                if self.cpu_only:
                    if settings.device=="cuda":
                        self._failure(job,"config",False)
                        return True
                    settings=replace(settings,device="cpu")
                execution=Execution(self.queue,job,interrupted)
                execution.context["execution_device"]=settings.device
                self.processor(source,settings,source_name=job.source_name,
                               output_dir=execution.output,temporary_dir=execution.root,execution=execution)
                execution.check()
                self.queue.complete(job,*execution.export_reference)
        except LeaseLost:
            if self.stop.is_set():
                self._failure(job,"worker",True)
        except (Denied,PermissionError):
            self._failure(job,"permission",False)
        except JobRejected:
            self._failure(job,"io",True)
        except (ValueError,TypeError):
            self._failure(job,"input",False)
        except TimeoutError:
            self._failure(job,"timeout",True)
        except (OSError,sqlite3.Error):
            self._failure(job,"io",True)
        except RuntimeError:
            self._failure(job,"worker",True)
        except Exception:
            # Isolate unexpected processor failures to this attempt without exposing input.
            self._failure(job, "internal", False)
        finally:
            finished.set()
            thread.join(timeout=6)
        return True

    def _failure(self, job, code, transient):
        with suppress(LeaseLost, sqlite3.Error):
            self.queue.fail(job,code,transient=transient)

    def serve(self, once=False):
        while not self.stop.is_set():
            try:
                ran=self.run_one()
            except (sqlite3.Error,OSError):
                if once:
                    raise
                self.stop.wait(2)
                continue
            if once:
                return
            if not ran:
                self.stop.wait(1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=os.environ.get("RKMMP_AUTH_ROOT"))
    parser.add_argument("--cpu-only",action="store_true",help="Use CPU for auto; reject explicit CUDA")
    parser.add_argument("--export-queue",action="store_true",help="Designate this worker as the single queue exporter")
    parser.add_argument("--once",action="store_true",help="Handle at most one available job")
    parser.add_argument("--initialize",action="store_true",help="Set up the queue and exit")
    args=parser.parse_args()
    if args.root is None:
        parser.error("Set RKMMP_AUTH_ROOT or supply --root")
    queue=AudioQueue(Accounts(args.root))
    if args.initialize:
        queue.initialize()
        return
    queue.ready()
    if os.getenv("RKMMP_AUTH_MODE") == "local":
        from src.windows_stand import contain_native_processes
        containment = contain_native_processes()
    stop=Event()
    for name in ("SIGINT","SIGTERM","SIGBREAK"):
        if hasattr(signal,name):
            signal.signal(getattr(signal,name),lambda *_:stop.set())
    if value := os.environ.get("RKMMP_WORKER_STOP_FILE"):
        marker = private_path(Path(value))

        def wait_for_stop():
            while not stop.wait(.25):
                if marker.is_file():
                    stop.set()

        Thread(target=wait_for_stop, name="worker-stop", daemon=True).start()
    start_metrics_server(metrics=(lambda:queue_metrics(queue)) if args.export_queue else None,
                         health=lambda:readiness("worker",queue))
    Worker(queue,stop=stop,cpu_only=args.cpu_only).serve(args.once)


if __name__=="__main__":
    main()
