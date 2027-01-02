"""Offline verified backup and restore, using SQLite's snapshot API."""
import argparse
from contextlib import closing
import json
from pathlib import Path, PurePosixPath
import shutil
import sqlite3

from src.access import Accounts, ID, private_path, private_root
from src.audio_checkpoint import checksum, write_atomic
from src.document_export import requires_manifest

_VERSION = 1
_NAMES = frozenset(("inputs","results","jobs"))
_SIDECARS = ("-wal","-shm","-journal")


def _safe_key(key):
    path = PurePosixPath(key)
    if path.is_absolute() or any(part in {"..","."} or ":" in part or "\\" in part for part in path.parts):
        raise ValueError("Invalid snapshot path")
    allowed = (path.parts == ("accounts.sqlite",)
               or (len(path.parts)==2 and path.parts[0]=="quarantine" and path.suffix==".sqlite"
                   and ID.fullmatch(path.stem))
               or (len(path.parts)>=3 and path.parts[0]=="users" and ID.fullmatch(path.parts[1])
                   and (path.parts[2] in _NAMES or path.parts[2:]==("rag.sqlite",))))
    if not allowed or key!=path.as_posix():
        raise ValueError("Unmanaged snapshot path")
    return path


def _walk(directory):
    for entry in private_path(directory).iterdir():
        checked=private_path(entry)
        if entry.name.endswith((".pending", *_SIDECARS)):
            continue
        if checked.is_dir():
            if checked.name.startswith("rkmm_stage1_") and directory.parent.name == "attempts":
                continue
            yield from _walk(checked)
        elif checked.is_file():
            yield checked


def _source_files(accounts):
    yield accounts.path
    with accounts.connection() as db:
        users=[row[0] for row in db.execute("SELECT id FROM users ORDER BY id")]
        has_queue=db.execute("SELECT 1 FROM sqlite_master WHERE name='audio_jobs'").fetchone()
        if has_queue and db.execute("SELECT 1 FROM audio_jobs WHERE status='running' LIMIT 1").fetchone():
            raise ValueError("Stop audio processing before snapshot")
        for table in ("audio_uploads", "local_previews"):
            if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone() and \
                    db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                raise ValueError("Resolve pending uploads before snapshot")
    source=accounts.root
    for owner in users:
        if not ID.fullmatch(owner):
            raise ValueError("Invalid owner in registry")
        home=private_path(source/"users"/owner)
        index=private_path(home/"rag.sqlite")
        if index.is_file():
            yield index
        for collection in sorted(_NAMES):
            folder=private_path(home/collection)
            if folder.exists():
                yield from _walk(folder)
    quarantine=private_path(source/"quarantine")
    if quarantine.exists():
        for snapshot in quarantine.glob("*.sqlite"):
            if ID.fullmatch(snapshot.stem) and private_path(snapshot).is_file():
                yield snapshot


def _sqlite(source,destination):
    with closing(sqlite3.connect(source.as_uri()+"?mode=ro",uri=True)) as original, \
            closing(sqlite3.connect(destination)) as output:
        original.backup(output)
        if output.execute("PRAGMA integrity_check").fetchall()!=[("ok",)]:
            raise ValueError("Invalid SQLite snapshot")
        return output.execute("PRAGMA user_version").fetchone()[0]


def _fresh(path,source):
    result=private_root(path)
    if result.exists() or result.is_relative_to(source) or source.is_relative_to(result):
        raise ValueError("Backup or restore must use a new disjoint directory")
    result.mkdir(parents=True,mode=0o700,exist_ok=False)
    return result


def backup(source,destination):
    accounts=Accounts(source)
    target=_fresh(destination,accounts.root)
    files={}
    for entry in _source_files(accounts):
        key=entry.relative_to(accounts.root).as_posix()
        path=target.joinpath(*_safe_key(key).parts)
        path.parent.mkdir(parents=True,exist_ok=True)
        version=None
        if path.suffix==".sqlite":
            version=_sqlite(entry,path)
        else:
            shutil.copyfile(entry,path)
        files[key]={"size":path.stat().st_size,"sha256":checksum(path),"schema":version}
    manifest={"format":_VERSION,"files":files}
    write_atomic(target/"manifest.json",json.dumps(manifest,indent=2).encode())
    verify(target)
    return manifest


def verify(source):
    base=private_root(source)
    manifest=json.loads(private_path(base/"manifest.json").read_text(encoding="utf-8"))
    files=manifest["files"]
    if manifest["format"]!=_VERSION or "accounts.sqlite" not in files:
        raise ValueError("Invalid backup manifest")
    for key,meta in files.items():
        path=private_path(base.joinpath(*_safe_key(key).parts))
        if path.stat().st_size!=meta["size"] or checksum(path)!=meta["sha256"]:
            raise ValueError("Backup checksum mismatch")
        if meta["schema"] is not None:
            with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
                if (db.execute("PRAGMA integrity_check").fetchall()!=[("ok",)]
                        or db.execute("PRAGMA user_version").fetchone()!=(meta["schema"],)):
                    raise ValueError("Database/schema mismatch")
    accounts=Accounts(base)
    with accounts.connection() as db:
        owners={row[0] for row in db.execute("SELECT id FROM users")}
        has_queue=db.execute("SELECT 1 FROM sqlite_master WHERE name='audio_jobs'").fetchone()
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Broken registry relationship")
        jobs=db.execute("SELECT id,owner,suffix,status,result,digest FROM audio_jobs").fetchall() if has_queue else []
        checkpoints=db.execute("""SELECT c.job,j.owner,c.stage,c.generation,c.digest FROM audio_checkpoints c
                                   JOIN audio_jobs j ON j.id=c.job""").fetchall() if has_queue else []
    if any(key.startswith("users/") and key.split("/")[1] not in owners for key in files):
        raise ValueError("File without an existing owner")
    def require_digest(key, expected):
        if key not in files or files[key]["sha256"] != expected:
            raise ValueError("Job checksum mismatch")

    for key in files:
        folder, _, filename = key.rpartition("/")
        if (filename.startswith("transcript.") and requires_manifest(folder)
                and folder + "/transcript.sha256.json" not in files):
            raise ValueError("Missing export checksum manifest")
        if not key.endswith(("/transcript.sha256.json", "/transcript.docx.sha256")):
            continue
        prefix = key.rsplit("/", 1)[0] + "/"
        with private_path(base / key).open("rb") as stream:
            raw = stream.read(1025)
        if len(raw) > 1024:
            raise ValueError("Invalid export checksum manifest")
        if key.endswith(".docx.sha256"):
            require_digest(prefix + "transcript.docx", raw.decode("ascii"))
            continue
        digests = json.loads(raw)
        if not isinstance(digests, dict) or set(digests) != {"txt", "docx", "json"}:
            raise ValueError("Invalid export checksum manifest")
        for ext, digest in digests.items():
            require_digest(prefix + "transcript." + ext, digest)

    exports = {}
    for key, owner, stage, generation, digest in checkpoints:
        prefix = f"users/{owner}/jobs/{key}/attempts/{generation}/"
        path = prefix + stage + ".json"
        require_digest(path, digest)
        if stage in {"prepare", "export"}:
            value = json.loads((base / path).read_bytes())["value"]
            if stage == "prepare":
                require_digest(prefix + "prepared.wav", value["digest"])
                if "original_digest" in value:
                    require_digest(prefix + "original.wav", value["original_digest"])
            else:
                folder = value["folder"]
                for ext in ("json", "txt", "docx"):
                    require_digest(prefix + f"output/{folder}/transcript.{ext}", value["digests"][ext])
                exports[key] = [generation, folder]
    for key, owner, suffix, status, result, digest in jobs:
        require_digest(f"users/{owner}/jobs/{key}/source{suffix}", digest)
        if status == "completed" and json.loads(result) != exports.get(key):
            raise ValueError("Missing or inconsistent job result")
    return manifest


def restore(source,destination):
    base=private_root(source)
    manifest=verify(base)
    target=_fresh(destination,base)
    for key in manifest["files"]:
        relative=_safe_key(key)
        path=target.joinpath(*relative.parts)
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(base.joinpath(*relative.parts),path)
    write_atomic(target/"manifest.json",json.dumps(manifest,indent=2).encode())
    verify(target)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("backup","verify","restore"))
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path,nargs="?")
    parser.add_argument("--offline",action="store_true",help="Confirm both apps and all workers are stopped")
    args=parser.parse_args()
    if args.action!="verify" and (not args.offline or args.destination is None):
        parser.error("Backup and restore require explicit offline operation and a new destination")
    try:
        result=verify(args.source) if args.action=="verify" else (
            backup(args.source,args.destination) if args.action=="backup" else restore(args.source,args.destination))
    except (OSError,ValueError,TypeError,KeyError,sqlite3.Error):
        parser.exit(1,"Backup verification or operation failed. Existing data was not overwritten.\n")
    print(f"Verified files: {len(result['files'])}")


if __name__=="__main__":
    main()
