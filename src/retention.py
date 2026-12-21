"""List or remove only old managed scratch PCM. Operator pauses services first."""
import argparse
from pathlib import Path
import re
from time import time

from src.access import Accounts, private_path
from src.audio_jobs import AudioQueue


def prune(accounts, *, days=7, apply=False, clock=time):
    if days<1:
        raise ValueError("Retention must be at least one day")
    queue=AudioQueue(accounts)
    cutoff=clock()-days*86400
    with accounts.connection(write=apply) as db:
        queue.check_schema(db)
        rows=db.execute("""SELECT id,owner FROM audio_jobs WHERE status IN ('completed','failed','cancelled')
                           AND done<?""",(cutoff,)).fetchall()
        found=[]
        for key,owner in rows:
            attempts=private_path(queue.job_root(owner,key)/"attempts")
            if not attempts.is_dir():
                continue
            for generation in attempts.iterdir():
                if not generation.name.isascii() or not generation.name.isdigit():
                    continue
                for folder in private_path(generation).glob("rkmm_stage1_*"):
                    if not private_path(folder).is_dir():
                        continue
                    for candidate in folder.iterdir():
                        if not re.fullmatch(r"audio_[0-9a-f]{32}\.wav",candidate.name):
                            continue
                        entry=private_path(candidate)
                        if entry.is_file() and entry.stat().st_mtime<cutoff:
                            found.append(entry.stat().st_size)
                            if apply:
                                entry.unlink()
        return len(found),sum(found)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--days",type=int,default=7)
    parser.add_argument("--apply-offline",action="store_true")
    args=parser.parse_args()
    count,size=prune(Accounts(args.root),days=args.days,apply=args.apply_offline)
    print(f"Mode={'apply' if args.apply_offline else 'dry-run'}, files={count}, bytes={size}")


if __name__=="__main__":
    main()
