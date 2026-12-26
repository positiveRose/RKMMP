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
        def drain_when_requested():
            while not Path(marker).is_file():
                sleep(.2)
            _stop_logging()

        Thread(target=drain_when_requested, daemon=True, name="web-log-drain").start()
    from streamlit.web import cli
    sys.argv=["streamlit","run",str(script),*options]
    cli.main()


if __name__=="__main__":
    main()
