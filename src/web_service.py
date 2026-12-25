"""Start a Streamlit app with its health listener available before the first session."""
import argparse
import sys

from config import ROOT
from src.health import readiness
from src.observability import start_metrics_server


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component",choices=("audio","rag"))
    args,options=parser.parse_known_args()
    start_metrics_server(health=lambda:readiness(args.component))
    script=ROOT / ("app.py" if args.component=="audio" else "rag_app.py")
    from streamlit.web import cli
    sys.argv=["streamlit","run",str(script),*options]
    cli.main()


if __name__=="__main__":
    main()
