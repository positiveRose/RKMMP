"""Report secret indicators and locations. Matched values are never emitted."""
import argparse
from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
from zipfile import BadZipFile, ZipFile

LIMIT = 16 * 1024**2
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules", "browser_probe"}
MEDIA = {".wav", ".mp3", ".mp4", ".flac", ".m4a", ".mkv", ".safetensors", ".npy", ".bin"}
RULES = {
    "deepseek_or_other_api_key": rb"(?<![A-Za-z0-9])sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{28,}(?![A-Za-z0-9_-])",
    "huggingface_token": rb"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{28,}(?![A-Za-z0-9])",
    "github_token": rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{35,})",
    "private_key": rb"-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----",
    "authorization_literal": rb"(?i)\bBearer[ \t]+[A-Za-z0-9._+/=-]{24,}",
    "deepseek_env_assignment": rb"""(?im)^[ \t]*(?:export[ \t]+|\$env:)?DEEPSEEK_API_KEY[ \t]*=[ \t]*['"]?sk-[A-Za-z0-9_-]{12,}""",
}
PATTERNS = {name: re.compile(pattern) for name, pattern in RULES.items()}


class Audit:
    def __init__(self):
        self.active = os.environ.get("DEEPSEEK_API_KEY", "").strip().encode()
        self.results = []
        self.counts = Counter()
        self.skipped = []

    def location(self, value):
        name = str(value)
        return self.active and name.replace(self.active.decode(), "[redacted]") or name

    def check(self, data, name, bucket):
        self.counts[bucket] += 1
        kinds = [kind for kind, pattern in PATTERNS.items() if pattern.search(data)]
        if self.active and (self.active in data or self.active.decode().encode("utf-16-le") in data):
            kinds.append("active_deepseek_key")
        # PowerShell and Windows editor exports can use UTF-16.
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            decoded = data.decode("utf-16", errors="replace").encode()
            kinds.extend(kind for kind, pattern in PATTERNS.items() if pattern.search(decoded))
        for kind in sorted(set(kinds)):
            self.results.append(dict(scope=bucket, location=self.location(name), type=kind))

    def skip(self, name, scope, reason):
        self.counts[f"{scope}_skipped_{reason}"] += 1
        if reason in ("read_error", "archive_error", "size_limit", "nested_archive"):
            self.skipped.append(dict(scope=scope, location=self.location(name), reason=reason))

    def archive(self, path, scope, *, label=None, depth=0):
        label = label or path
        try:
            with ZipFile(path) as archive:
                for entry in archive.infolist():
                    if entry.is_dir():
                        continue
                    name = f"{label}!{entry.filename}"
                    suffix = Path(entry.filename).suffix.lower()
                    if suffix in MEDIA:
                        self.skip(name, scope, "media")
                    elif entry.file_size > LIMIT:
                        self.skip(name, scope, "size_limit")
                    elif suffix in (".7z", ".rar", ".gz") or (depth >= 2 and suffix == ".zip"):
                        self.skip(name, scope, "nested_archive")
                    else:
                        try:
                            with archive.open(entry) as stream:
                                data = stream.read(LIMIT + 1)
                            if suffix in (".zip", ".docx", ".xlsx", ".pptx") and depth < 2:
                                self.archive(BytesIO(data), scope, label=name, depth=depth + 1)
                            else:
                                self.check(data, name, scope)
                        except (OSError, RuntimeError, BadZipFile, NotImplementedError):
                            self.skip(name, scope, "archive_error")
        except (OSError, BadZipFile, NotImplementedError):
            self.skip(label, scope, "archive_error")

    def files(self, root, scope):
        for folder, dirs, names in os.walk(root, onerror=lambda e: self.skip(e.filename, scope, "read_error")):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not Path(folder, d).is_symlink()]
            for name in names:
                path = Path(folder, name)
                try:
                    suffix = path.suffix.lower()
                    if path.is_symlink() or suffix in MEDIA:
                        self.skip(path, scope, "media_or_symlink")
                    elif suffix in (".zip", ".docx", ".xlsx", ".pptx"):
                        self.archive(path, "delivery_archive" if suffix == ".zip" else scope)
                    elif suffix in (".7z", ".rar", ".gz") or path.stat().st_size > LIMIT:
                        self.skip(path, scope, "size_limit")
                    else:
                        self.check(path.read_bytes(), path, scope)
                except OSError:
                    self.skip(path, scope, "read_error")

    def git(self, root):
        def git(*args):
            return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True).stdout

        try:
            git("rev-parse", "--show-toplevel")
        except FileNotFoundError:
            return "git_unavailable"
        except subprocess.CalledProcessError:
            return "no_repository"
        try:
            index = [entry.split(b"\t", 1) for entry in git("ls-files", "-s", "-z").split(b"\0") if entry]
            history = [line.split(b" ", 1) for line in git(
                "rev-list", "--objects", "--all", "--reflog").splitlines()]
            for object_id, name in [(left.split()[1], name) for left, name in index]:
                self.git_object(git, object_id, os.fsdecode(name), "git_index")
            for row in history:
                self.git_object(git, row[0], os.fsdecode(row[-1]), "git_history")
        except (OSError, subprocess.CalledProcessError):
            return "incomplete"
        return "scanned"

    def git_object(self, git, object_id, name, scope):
        oid = object_id.decode("ascii")
        kind = git("cat-file", "-t", oid).strip()
        if kind in (b"blob", b"commit", b"tag"):
            if int(git("cat-file", "-s", oid)) > LIMIT:
                self.skip(oid + " " + name, scope, "size_limit")
            else:
                self.check(git("cat-file", kind.decode("ascii"), oid), oid + " " + name, scope)

    def delivery(self, root, inventory):
        scope = "delivery_allowlist"
        for line in inventory.read_text(encoding="utf-8-sig").splitlines():
            path = (root / line).resolve()
            if not line or not path.is_relative_to(root) or not path.is_file():
                self.skip(line, scope, "read_error")
                continue
            try:
                if path.stat().st_size > LIMIT:
                    self.skip(path, scope, "size_limit")
                elif path.suffix.lower() in (".zip", ".docx", ".xlsx", ".pptx"):
                    self.archive(path, scope)
                else:
                    self.check(path.read_bytes(), path, scope)
            except OSError:
                self.skip(path, scope, "read_error")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--extra", type=Path, action="append", default=[])
    parser.add_argument("--delivery-list", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = Audit()
    roots = [args.root.resolve(), *(p.resolve() for p in args.extra)]
    for i, root in enumerate(roots):
        if not root.is_dir():
            audit.skip(root, "extra_artifact", "read_error")
            continue
        audit.files(root, "project" if i == 0 else "extra_artifact")
    if args.delivery_list:
        audit.delivery(roots[0], args.delivery_list)
    report = dict(git={audit.location(root): audit.git(root) for root in roots if root.is_dir()},
                  counts=dict(audit.counts), findings=audit.results,
                  unverified=audit.skipped, excluded_dirs=sorted(SKIP_DIRS),
                  release_blocked=bool(audit.results or audit.skipped),
                  allowlist_blocked=(any(item["scope"] == "delivery_allowlist"
                                         for item in audit.results + audit.skipped)
                                     if args.delivery_list else None))
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    print(json.dumps(dict(git=report["git"], counts=report["counts"], findings=len(audit.results),
                          unverified=len(audit.skipped), release_blocked=report["release_blocked"]),
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
