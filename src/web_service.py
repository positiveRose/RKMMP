"""Start a Streamlit app with its health listener available before the first session."""
import argparse
import os
from pathlib import Path
import sys
from threading import Thread
from time import sleep

from config import ROOT
from src.health import readiness
from src.observability import start_metrics_server, _stop_logging


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component",choices=("audio","rag"))
    args,options=parser.parse_known_args()
    start_metrics_server(health=lambda:readiness(args.component))
    script=ROOT / ("app.py" if args.component=="audio" else "rag_app.py")
    if marker := os.environ.get("RKMMP_WEB_STOP_FILE"):
        from streamlit.runtime import Runtime

        def stop_when_requested():
            while not Path(marker).is_file():
                sleep(.2)
            while not Runtime.exists():
                sleep(.1)
            Runtime.instance().stop()

        Thread(target=stop_when_requested, daemon=True, name="web-shutdown").start()
    from streamlit.web import cli
    sys.argv=["streamlit","run",str(script),*options]
    try:
        cli.main()
    finally:
        _stop_logging()


if __name__=="__main__":
    main()
