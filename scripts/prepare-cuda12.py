"""Prepare only the CUDA 12 libraries required by CTranslate2 on Windows."""
import argparse
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ARCHIVE_SHA256 = "7c78215c3af4f62e63f2b2e360f1722fc719b0853c7ac22666483d9810613a4c"
DLLS = ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll")


def prepare(archive: Path, destination: Path):
    with archive.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the official PyTorch 2.11.0+cu128 CPython 3.12 Windows AMD64 wheel")
        source.seek(0)
        with ZipFile(source) as wheel:
            if destination.exists():
                raise FileExistsError(destination)
            with TemporaryDirectory(dir=destination.parent) as tmp:
                stage = Path(tmp) / "libraries"
                stage.mkdir()
                for name in DLLS:
                    with wheel.open("torch/lib/" + name) as member, (stage / name).open("xb") as target:
                        copyfileobj(member, target)
                if destination.exists():
                    raise FileExistsError(destination)
                stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path, help="New directory under the protected runtime root")
    args = parser.parse_args()
    prepare(args.archive, args.destination)
