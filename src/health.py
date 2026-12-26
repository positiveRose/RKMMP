"""Loopback-friendly readiness and durable queue telemetry."""
import os
from pathlib import Path
import sqlite3

from src.access import Accounts, issuer_url
from src.audio_jobs import AudioQueue, JobRejected, QUEUE_BUCKETS

_STATES=("queued","running","retry_wait","completed","failed","cancelled")
_EVENTS=("enqueued","retry_wait","failed","completed","cancelled","recovered","manual_retry",
         "rejected_queue_full","rejected_rate_limit","rejected_disk","owner_revoked")


def readiness(component, queue=None):
    if component != "worker" and os.getenv("RKMMP_AUTH_MODE")=="demo":
        return {"status":"healthy","component":component,"mode":"demo"}
    try:
        if component!="worker":
            from src.streamlit_auth import oidc_configured
            if (not issuer_url(os.environ.get("RKMMP_OIDC_ISSUER")) or not oidc_configured()):
                return {"status":"unavailable","component":component,"authentication":"unconfigured"}
        if queue is None:
            value=os.environ.get("RKMMP_AUTH_ROOT")
            if not value:
                return {"status":"unavailable","component":component,"storage":"unconfigured"}
            queue=AudioQueue(Accounts(Path(value)))
        with queue.accounts.connection() as db:
            if component in {"audio","worker"}:
                queue.check_schema(db)
                now = queue.clock()
                heartbeat, = db.execute("SELECT max(seen) FROM audio_workers WHERE seen<=?", (now,)).fetchone()
        try:
            queue.check_storage()
        except JobRejected:
            return {"status":"unavailable","component":component,"storage":"low_space"}
        if component in {"audio","worker"} and (heartbeat is None or now-heartbeat>20):
            return {"status":"degraded" if component=="audio" else "unavailable",
                    "component":component,"worker":"absent"}
        return {"status":"healthy","component":component,"storage":"ready"}
    except (OSError,ValueError,RuntimeError,sqlite3.Error,JobRejected):
        return {"status":"unavailable","component":component,"storage":"unavailable"}


def queue_metrics(queue):
    now=queue.clock()
    with queue.accounts.connection() as db:
        db.execute("BEGIN")
        counts=dict(db.execute("SELECT status,count(*) FROM audio_jobs GROUP BY status"))
        oldest,=db.execute("SELECT min(created) FROM audio_jobs WHERE status IN ('queued','retry_wait')").fetchone()
        age,=db.execute("SELECT max(seen) FROM audio_workers WHERE seen<=?", (now,)).fetchone()
        events=dict(db.execute("SELECT event,count FROM audio_events"))
        durations=db.execute("SELECT kind,bucket,count,total FROM audio_latency").fetchall()

    out=[]
    def metric(name, kind, description, samples):
        out.extend((f"# HELP rkmmp_{name} {description}\n", f"# TYPE rkmmp_{name} {kind}\n"))
        for suffix,labels,value in samples:
            out.append(f"rkmmp_{name}{suffix}{labels} {value}\n")

    metric("queue_jobs","gauge","Durable job counts by state",
           [("",f'{{status="{key}"}}',counts.get(key,0)) for key in _STATES])
    metric("queue_events_total","counter","Durable queue transitions and admission outcomes",
           [("",f'{{status="{key}"}}',events.get(key,0)) for key in _EVENTS])
    metric("queue_oldest_wait_seconds","gauge","Age of the oldest queued job",
           [("","",max(0,now-oldest) if oldest is not None else 0)])
    metric("worker_available","gauge","At least one recent worker heartbeat",
           [("","",int(age is not None and 0<=now-age<=20))])
    if age is not None:
        metric("worker_heartbeat_age_seconds","gauge","Age of the most recent worker heartbeat",
               [("","",max(0,now-age))])
    try:
        queue.check_storage()
        storage_ok = 1
    except JobRejected:
        storage_ok = 0
    metric("queue_storage_available", "gauge", "Storage and temporary volume reserves available",
           [("", "", storage_ok)])
    metric("queue_disk_free_bytes","gauge","Free bytes available to audio queue storage",
           [("","",queue.disk_free())])
    metric("queue_disk_reserve_bytes","gauge","Minimum configured storage free-space reserve",
           [("","",queue.limits.reserve_mib*1024**2)])
    for name in ("wait","processing"):
        buckets={index:(count,total) for kind,index,count,total in durations if kind==name}
        total=sum(v[1] for v in buckets.values())
        count=0
        samples=[]
        for index,edge in enumerate((*QUEUE_BUCKETS,"+Inf")):
            count+=buckets.get(index,(0,0))[0]
            samples.append(("_bucket",f'{{le="{edge}"}}',count))
        samples.extend((("_sum","",total),("_count","",count)))
        metric("queue_"+name+"_seconds","histogram","Persisted audio queue duration",samples)
    return "".join(out)
