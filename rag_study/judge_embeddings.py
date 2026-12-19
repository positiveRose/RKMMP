"""Persistent stdin/stdout RPC for E5 in its existing isolated environment."""
import json
import os
from config import AI_STORAGE, ROOT, project_path
import sys

from src.rag.embeddings import E5, REVISION

E5_PATH = project_path(os.getenv("RKMMP_RAG_E5") or AI_STORAGE / "models" / "multilingual-e5-small" / REVISION)
E5_PYTHON = project_path(os.getenv("RKMMP_E5_PYTHON") or ROOT / ".venv-e5" / (
    "Scripts/python.exe" if os.name == "nt" else "bin/python"))
READY = {"status": "ready"}


if __name__ == "__main__":
    provider = E5(E5_PATH, "cpu")
    if sys.argv[1:] == ["--ready"]:
        print(json.dumps(READY), flush=True)
    for line in sys.stdin:
        try:
            response = {"vectors": provider.encode(json.loads(line), "query").tolist()}
        except (ValueError, RuntimeError) as error:
            response = {"error": str(error)}
        print(json.dumps(response, allow_nan=False), flush=True)
