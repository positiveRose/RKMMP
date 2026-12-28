import os
from pathlib import Path
import json
from uuid import uuid4
from src.access import Denied, ID, private_path, private_root
from src.audio_checkpoint import write_atomic


def create_profile(parent):
    """Only create a new dedicated directory. Never adopt another deployment's registry."""
    from src.windows_monitoring import writable_private_folder

    root = private_root(Path(parent).absolute() / "RKMMP-Local")
    marker = private_path(root / "local-profile.json")
    if not root.exists():
        root.mkdir(parents=True, mode=0o700, exist_ok=False)
        writable_private_folder(root)
        write_atomic(marker, json.dumps({"schema": 1, "subject": uuid4().hex}).encode())
    if not marker.is_file():
        raise Denied("configuration")
    if os.name != "nt" and (root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077):
        raise Denied("configuration")
    writable_private_folder(root, verify_only=True)
    data = json.loads(marker.read_text("utf8"))
    if data.keys() != {"schema", "subject"} or data["schema"] != 1 or not ID.fullmatch(data["subject"]):
        raise Denied("configuration")
    return root, data["subject"]
