"""Read-only validation of the native monitoring stack on loopback."""
import argparse
from base64 import b64encode
import json
from pathlib import Path
import re
import subprocess
from src.child_environment import child_environment
from time import monotonic, sleep, time
from urllib.parse import urlencode
from urllib.request import build_opener, ProxyHandler, Request, HTTPRedirectHandler

from src.access import private_path, private_root
from src.windows_monitoring import ROOT, installed
from src.windows_stand import active, read_state

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


CLIENT = build_opener(ProxyHandler({}), NoRedirect())


def request(port,path,auth=None,*,timeout=4):
    if not isinstance(port,int) or not 1<=port<=65535 or not path.startswith("/"):
        raise ValueError("Invalid local verification target")
    headers={"Authorization":auth} if auth else {}
    with CLIENT.open(Request(f"http://127.0.0.1:{port}"+path,headers=headers),timeout=timeout) as response:
        return response.read(2*1024**2)


def current(select,port):
    data=json.loads(request(port,"/api/v1/query?"+urlencode({"query":select})))
    if data["status"]!="success":
        raise RuntimeError("PromQL query failed")
    return data["data"]["result"]


def stable_targets(history, *, required=5, interval=15, now=None):
    expected = {"rkmmp_audio", "rkmmp_rag", "rkmmp_worker"}
    if len(history) != len(expected) or {row["metric"].get("job") for row in history} != expected:
        return False
    for row in history:
        tail = row["values"][-required:]
        if len(tail) != required or any(float(value) != 1 for _, value in tail):
            return False
        if now is not None and not 0 <= now - tail[-1][0] <= 1.5 * interval:
            return False
        if any(not 0 < newer[0] - older[0] <= 1.5 * interval for older, newer in zip(tail, tail[1:])):
            return False
    return True


def check_prometheus(runtime,state,port):
    worker=state["services"].get("worker")
    until=monotonic()+110
    while monotonic()<until:
        up=current('up{job=~"rkmmp_audio|rkmmp_rag|rkmmp_worker"}[2m]',port)
        if stable_targets(up, now=time()):
            summary = {"up": len(up), "consecutive_scrapes": 5}
            if not worker:
                return summary | {"queue_metric_verified": False, "mode": "external"}
            if not active(worker):
                raise RuntimeError("Managed worker stopped during verification")
            payload=request(worker["port"],"/metrics").decode("utf-8")
            found=re.search(r'^rkmmp_queue_events_total\{status="completed"\} ([0-9]+)$',payload,re.M)
            scraped=current('rkmmp_queue_events_total{status="completed"}',port)
            if found and len(scraped)==1 and float(scraped[0]["value"][1])==int(found[1]):
                return summary | {"queue_metric_verified": True, "queue_completed": int(found[1])}
        sleep(3)
    raise RuntimeError("Timed out waiting for scrape and matching values")


def panel_sources(dashboard):
    def datasource(item):
        source = item.get("datasource") or {}
        return source.get("type"), source.get("uid")

    return sorted((panel["id"], datasource(panel), sorted(
        (target["refId"], target["expr"], datasource(target))
        for target in panel.get("targets", []))) for panel in dashboard["panels"])


def grafana_provisioned(runtime, port, *, deadline=None, prometheus_port=None):
    # The bootstrap credential exists only in the ACL-protected native runtime directory.
    password=private_path(runtime/"grafana"/"private"/"bootstrap").read_bytes().strip()
    auth="Basic "+b64encode(b"admin:"+password).decode("ascii")

    def read(path):
        remaining = 4 if deadline is None else min(4, deadline - monotonic())
        if remaining <= 0:
            raise TimeoutError("Grafana readiness deadline reached")
        return json.loads(request(port, path, auth, timeout=remaining))

    source = read("/api/datasources/uid/rkmmp-prom")
    if source.get("type")!="prometheus" or not source.get("url","").startswith("http://127.0.0.1:"):
        raise ValueError("Provisioned datasource mismatch")
    if prometheus_port is not None and source["url"] != f"http://127.0.0.1:{prometheus_port}":
        raise ValueError("Unexpected Prometheus port")
    files=list((ROOT/"deploy/grafana/dashboards").glob("*.json"))
    if not files:
        raise ValueError("Missing dashboard definitions")
    proxy = read("/api/datasources/proxy/uid/rkmmp-prom/api/v1/query?query=up")
    if proxy.get("status") != "success" or not isinstance(proxy.get("data", {}).get("result"), list):
        raise ValueError("Prometheus datasource unavailable")
    for file in files:
        local=json.loads(file.read_text(encoding="utf-8"))
        remote = read("/api/dashboards/uid/" + local["uid"])
        actual = remote["dashboard"]
        if actual["title"] != local["title"] or panel_sources(actual) != panel_sources(local):
            raise ValueError("Provisioned dashboard mismatch")
    return auth, files


def check_grafana(runtime,port):
    auth, files = grafana_provisioned(runtime, port)
    evaluated = with_samples = 0
    for file in files:
        local = json.loads(file.read_text(encoding="utf-8"))
        for panel in local["panels"]:
            for target in panel.get("targets", []):
                query = urlencode({"query": target["expr"]})
                proxy = json.loads(request(port, "/api/datasources/proxy/uid/rkmmp-prom/api/v1/query?" + query,
                                           auth))
                if proxy["status"] != "success":
                    raise RuntimeError("Grafana panel query failed")
                evaluated += 1
                with_samples += bool(proxy["data"]["result"])
    return {"datasource": True, "dashboards": len(files), "panel_queries": evaluated,
            "queries_with_samples": with_samples}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime",required=True,type=Path)
    parser.add_argument("--monitoring-root",required=True,type=Path)
    args=parser.parse_args()
    runtime=private_root(args.runtime.absolute())
    state=read_state(runtime)
    try:
        if not active(state):
            raise RuntimeError("Start this native runtime first")
        prom=state["services"].get("prometheus",{})
        grafana=state["services"].get("grafana",{})
        if not active(prom) or not active(grafana):
            raise RuntimeError("Both native monitoring processes are required")
        tool=installed(private_root(args.monitoring_root.absolute()),"prometheus")["promtool"]
        folder=ROOT/"deploy/prometheus"
        subprocess.run([str(tool),"test","rules","alerts.test.yml"],cwd=folder,
                       env=child_environment("promtool"),capture_output=True,check=True,timeout=45)
        result={"alert_rule_test":True,"prometheus":check_prometheus(runtime,state,prom["port"]),
                "grafana":check_grafana(runtime,grafana["port"])}
    except (OSError,ValueError,RuntimeError,KeyError,TypeError,subprocess.SubprocessError) as error:
        parser.exit(1,f"Monitoring verification incomplete ({type(error).__name__}). Check local state and logs.\n")
    print(json.dumps(result))


if __name__=="__main__":
    main()
