"""Install and configure pinned official portable Windows monitoring binaries."""
import argparse
from base64 import b64encode
from hashlib import file_digest
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import secrets
import shutil
import stat
import subprocess
from src.child_environment import child_environment, powershell
import tarfile
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler
from zipfile import ZipFile
from uuid import uuid4

from src.access import private_path, private_root
from src.storage_space import Requirement, check_space, system_warning
from src.audio_checkpoint import process_lock, write_atomic

ROOT = Path(__file__).resolve().parents[1]
# Published digests for the Windows AMD64 standalone archives.
PACKAGES = {
    "prometheus": ("3.13.7",
                   "https://github.com/prometheus/prometheus/releases/download/v3.13.7/prometheus-3.13.7.windows-amd64.zip",
                   "425a8f6abe9c251f3534803b45db1af59bda57449e2c294df3250b78085546a8",
                   "https://prometheus.io/download/"),
    "grafana": ("13.4.0", "https://dl.grafana.com/grafana/release/13.4.0/grafana_13.4.0_47910217634_windows_amd64.tar.gz",
                "f08399b77b1725de5bdd127d819c642ce8c90bd00ace72f7a7215916ce610029",
                "https://grafana.com/grafana/download/13.4.0?edition=oss&platform=windows"),
}
_HOSTS = frozenset(("github.com", "release-assets.githubusercontent.com", "dl.grafana.com"))
_MAX_EXTRACT = 3 * 1024**3


def digest(path):
    with private_path(path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


class OfficialRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlsplit(newurl)
        if parsed.scheme != "https" or parsed.hostname not in _HOSTS or parsed.username or parsed.password:
            raise OSError("Unapproved download destination")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def safe_archive_path(root, name):
    key = PurePosixPath(name.rstrip("/"))
    if (not key.parts or key.is_absolute() or "\\" in name
            or any(p in {".",".."} or ":" in p or p.endswith((" ","."))
                   or PureWindowsPath(p).is_reserved() for p in key.parts)):
        raise ValueError("Unsafe path in official archive")
    return root.joinpath(*key.parts)


def extract(archive, root):
    seen = set()
    total = 0

    def inspect(name, size, directory):
        nonlocal total
        path = safe_archive_path(root, name)
        identity = str(path).casefold()
        if identity in seen:
            raise ValueError("Duplicate path in archive")
        seen.add(identity)
        total += size
        if total > _MAX_EXTRACT or len(seen) > 250_000:
            raise ValueError("Archive exceeds extraction budget")
        (path if directory else path.parent).mkdir(parents=True, exist_ok=True)
        return path

    if archive.suffix == ".zip":
        with ZipFile(archive) as source:
            for item in source.infolist():
                mode = (item.external_attr >> 16) & 0xFFFF
                if stat.S_ISLNK(mode):
                    raise ValueError("Linked archive entry")
                path = inspect(item.filename, item.file_size, item.is_dir())
                if not item.is_dir():
                    with source.open(item) as payload, path.open("xb") as target:
                        shutil.copyfileobj(payload, target)
    else:
        with tarfile.open(archive, "r:gz") as source:
            for item in source:
                if not (item.isfile() or item.isdir()):
                    raise ValueError("Unsupported archive entry")
                path = inspect(item.name, item.size, item.isdir())
                if item.isfile():
                    with source.extractfile(item) as payload, path.open("xb") as target:
                        shutil.copyfileobj(payload, target)


def installed(root, name):
    release, url, checksum, _ = PACKAGES[name]
    target = private_path(root / (name + "-" + release))
    receipt = json.loads(private_path(target / "installation.json").read_text(encoding="utf-8"))
    if receipt["archive_sha256"] != checksum:
        raise ValueError("Unexpected installation receipt")
    exact = {"prometheus":{"prometheus","promtool"}, "grafana":{"grafana"}}[name]
    binaries = receipt["binaries"]
    if set(binaries) != exact:
        raise ValueError("Incomplete installation receipt")
    archive = private_path(root / "archives" / url.rsplit("/", 1)[-1])
    if digest(archive) != checksum:
        raise ValueError("Official archive checksum mismatch")
    if archive.suffix == ".zip":
        with ZipFile(archive) as original:
            for item in binaries.values():
                entry = safe_archive_path(target, item["path"])
                with original.open(item["path"]) as archived:
                    expected = file_digest(archived, "sha256").hexdigest()
                if digest(entry) != expected or item["sha256"] != expected:
                    raise ValueError("Installed executable checksum mismatch")
    else:
        with tarfile.open(archive, "r:gz") as original:
            for item in binaries.values():
                entry = safe_archive_path(target, item["path"])
                (archived_file,) = (member for member in original.getmembers()
                                    if PurePosixPath(member.name).as_posix()==item["path"])
                if not archived_file.isfile():
                    raise ValueError("Invalid archive executable")
                with original.extractfile(archived_file) as archived:
                    expected = file_digest(archived, "sha256").hexdigest()
                if digest(entry) != expected or item["sha256"] != expected:
                    raise ValueError("Installed executable checksum mismatch")
    return {key: safe_archive_path(target, item["path"]) for key, item in binaries.items()}


def install(root, name, local_archive=None):
    release, url, expected, reference = PACKAGES[name]
    target = root / (name + "-" + release)
    with process_lock(root / (name + ".install.lock")):
        if target.exists():
            installed(root, name)
            return
        check_space(Requirement(root, 4 * 1024**3))
        downloads = private_path(root / "archives")
        downloads.mkdir(exist_ok=True)
        archive = private_path(downloads / url.rsplit("/", 1)[-1])
        if local_archive is not None:
            local_archive = private_path(local_archive.absolute())
            if digest(local_archive) != expected:
                raise ValueError("Imported archive differs from official checksum")
            if not archive.exists():
                partial = archive.with_name(archive.name + "." + uuid4().hex + ".partial")
                try:
                    with local_archive.open("rb") as source, partial.open("xb") as file:
                        shutil.copyfileobj(source, file)
                    if digest(partial) != expected:
                        raise ValueError("Copied archive differs from official checksum")
                    partial.rename(archive)
                finally:
                    partial.unlink(missing_ok=True)
        if not archive.exists():
            partial = archive.with_name(archive.name + "." + uuid4().hex + ".partial")
            try:
                with build_opener(OfficialRedirect()).open(url, timeout=30) as source, partial.open("xb") as file:
                    remaining = 512 * 1024**2
                    while chunk := source.read(1024**2):
                        remaining -= len(chunk)
                        if remaining < 0:
                            raise ValueError("Download exceeds permitted archive size")
                        file.write(chunk)
                if digest(partial) != expected:
                    raise ValueError("Downloaded archive differs from official checksum")
                partial.rename(archive)
            finally:
                partial.unlink(missing_ok=True)
        if digest(archive) != expected:
            raise ValueError("Cached archive differs from official checksum")
        staged = root / (".install-" + uuid4().hex)
        staged.mkdir(exist_ok=False)
        extract(archive, staged)
        binaries = {}
        names = {"prometheus": ("prometheus.exe","promtool.exe"),
                 "grafana": ("grafana.exe",)}[name]
        for executable in names:
            (entry,) = staged.rglob(executable)
            binaries[entry.stem] = {"path":entry.relative_to(staged).as_posix(), "sha256":digest(entry)}
        record = {"version":release, "official_url":url, "checksum_source":reference,
                  "archive_sha256":expected, "archive_bytes":archive.stat().st_size, "binaries":binaries}
        write_atomic(staged / "installation.json", json.dumps(record, indent=2).encode())
        staged.rename(target)
        installed(root, name)


class PrivateAclError(PermissionError):
    """Fixed stage and numeric exit status, without PowerShell output."""


def writable_private_folder(folder, *, verify_only=False):
    folder = private_path(folder)
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    if os.name == "nt":
        # Run the same script on Windows PowerShell 5.1 regardless of native quoting.
        script = """
$ErrorActionPreference = 'Stop'
$stage = 10
try {
    $sid = [Security.Principal.WindowsIdentity]::GetCurrent().User
    $p = $env:RKMMP_ACL_TARGET
    $stage = 11
    $old = [IO.Directory]::GetAccessControl($p)
    $stage = 12
    $type = [Security.Principal.SecurityIdentifier]
    $rule = [Security.AccessControl.FileSystemAccessRule]::new(
        $sid, 'FullControl', 'ContainerInherit,ObjectInherit', 'None', 'Allow')
    function Test-PrivateDirectory($acl) {
        $rules = @($acl.GetAccessRules($true, $true, $type))
        return ($acl.AreAccessRulesProtected -and $acl.GetOwner($type).Equals($sid) -and
            $rules.Count -eq 1 -and $rules[0].IdentityReference.Equals($sid) -and
            $rules[0].FileSystemRights -eq $rule.FileSystemRights -and
            $rules[0].AccessControlType -eq $rule.AccessControlType -and
            $rules[0].InheritanceFlags -eq $rule.InheritanceFlags -and
            $rules[0].PropagationFlags -eq $rule.PropagationFlags -and !$rules[0].IsInherited)
    }
    $stage = 13
    if (Test-PrivateDirectory $old) { exit 0 }
    if ($env:RKMMP_ACL_VERIFY_ONLY -eq "1") { exit 13 }
    $stage = 14
    $acl = [Security.AccessControl.DirectorySecurity]::new()
    $acl.SetAccessRuleProtection($true, $false)
    $acl.AddAccessRule($rule)
    $stage = 15
    if (!$old.GetOwner($type).Equals($sid)) { $acl.SetOwner($sid) }
    $stage = 16
    [IO.Directory]::SetAccessControl($p, $acl)
    $stage = 17
    if (!(Test-PrivateDirectory ([IO.Directory]::GetAccessControl($p)))) { exit 17 }
    exit 0
} catch {
    exit $stage
}
"""
        encoded = b64encode(script.encode("utf-16-le")).decode("ascii")
        stages = {10: "identity", 11: "read", 12: "rule", 13: "inspect",
                  14: "protect", 15: "owner", 16: "apply", 17: "verify"}
        try:
            result = subprocess.run(
                [powershell(), "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                env=dict(child_environment("acl"), RKMMP_ACL_TARGET=str(folder),
                         RKMMP_ACL_VERIFY_ONLY="1" if verify_only else "0"),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
        except (OSError, KeyError, ValueError, subprocess.SubprocessError):
            raise PrivateAclError("Private directory ACL failed (launch)") from None
        if result.returncode:
            stage = stages.get(result.returncode, "startup")
            raise PrivateAclError(f"Private directory ACL failed ({stage}, {result.returncode})")
    elif folder.stat().st_mode & 0o077:
        raise PermissionError("Use a private monitoring directory")
    return folder


def monitor_services(monitoring, runtime, ports, name):
    if monitoring is None:
        raise RuntimeError("Supply the portable monitoring installation root")
    binaries=installed(private_root(monitoring.absolute()), name)
    home=private_path(runtime / name)
    home.mkdir(exist_ok=True)
    if name == "prometheus":
        config = home / "prometheus.yml"
        shutil.copyfile(ROOT/"deploy/prometheus/alerts.yml", home/"alerts.yml")
        targets = {key: ports[key+"_metrics"] for key in ("audio","rag")}
        # Local serves audio and RAG metrics from one registry. Scraping the
        # same endpoint under two job names doubles sums in the dashboards.
        if targets["audio"] == targets["rag"]:
            del targets["rag"]
        targets["worker"]=ports["worker"]
        lines = ["global:","  scrape_interval: 15s","  evaluation_interval: 15s",
                 'rule_files: ["alerts.yml"]', 'storage:', '  tsdb:', '    retention:',
                 '      time: 15d', '      size: 1GB', "scrape_configs:"]
        for label, port in targets.items():
            lines.extend((f"  - job_name: rkmmp_{label}",
                          f'    static_configs: [{{targets: ["127.0.0.1:{port}"]}}]'))
        config.write_text("\n".join(lines)+"\n",encoding="utf-8")
        subprocess.run([str(binaries["promtool"]),"check","config",str(config)],cwd=home,
                       env=child_environment("promtool"),capture_output=True,check=True,timeout=20)
        command = [str(binaries[name]), f"--config.file={config}",
                   f"--web.listen-address=127.0.0.1:{ports[name]}",f"--storage.tsdb.path={home/'tsdb'}"]
        return name,command,{},(ports[name],"/-/ready"),home

    for folder in ("data", "logs", "plugins"):
        private_path(home / folder).mkdir(exist_ok=True)
    private=writable_private_folder(home/"private")
    password=private_path(private/"bootstrap")
    if not password.exists():
        write_atomic(password, secrets.token_urlsafe(36).encode("ascii"))
    if len(password.read_bytes().strip()) < 32:
        raise ValueError("Grafana bootstrap file is incomplete")
    provision=home/"provisioning"
    for folder in ("datasources","dashboards","plugins","alerting"):
        (provision/folder).mkdir(parents=True,exist_ok=True)
    source=(ROOT/"deploy/grafana/provisioning/datasources/rkmmp.yml").read_text()
    source=source.replace("http://prometheus:9090",f"http://127.0.0.1:{ports['prometheus']}")
    (provision/"datasources/rkmmp.yml").write_text(source,encoding="utf-8")
    dashboards=(ROOT/"deploy/grafana/provisioning/dashboards/rkmmp.yml").read_text()
    dashboards=dashboards.replace("/var/lib/grafana/dashboards", json.dumps((ROOT/"deploy/grafana/dashboards").as_posix()))
    (provision/"dashboards/rkmmp.yml").write_text(dashboards,encoding="utf-8")
    binary=binaries["grafana"]
    env=dict(GF_PATHS_DATA=str(home/"data"),GF_PATHS_LOGS=str(home/"logs"),
             GF_PATHS_PLUGINS=str(home/"plugins"),GF_PATHS_PROVISIONING=str(provision),
             GF_SERVER_HTTP_ADDR="127.0.0.1",GF_SERVER_HTTP_PORT=str(ports[name]),
             GF_SECURITY_ADMIN_PASSWORD="$__file{"+password.as_posix()+"}",
             GF_AUTH_ANONYMOUS_ENABLED="false",GF_USERS_ALLOW_SIGN_UP="false",
             GF_ANALYTICS_REPORTING_ENABLED="false",GF_ANALYTICS_CHECK_FOR_UPDATES="false",
             GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES="false",GF_PLUGINS_PREINSTALL_DISABLED="true",
             GF_PLUGINS_CHECK_FOR_UPDATES="false", GF_LOG_MODE="file")
    # Keep the journal mode of existing installations. For new runtimes, WAL
    # avoids a rollback journal cycle for each of the initial migrations.
    wal = private_path(private / "sqlite-wal")
    database = private_path(home / "data" / "grafana.db")
    if not wal.exists() and not database.exists():
        write_atomic(wal, b"1")
    if wal.is_file():
        env["GF_DATABASE_WAL"] = "true"
    return name,[str(binary),"server","--homepath",str(binary.parent.parent)],env,(ports[name],"/api/health"),home


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component",choices=(*PACKAGES,"all"))
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--archive",type=Path)
    args=parser.parse_args()
    root=private_root(args.root.absolute())
    if warning := system_warning():
        print(warning)
    if args.archive and args.component=="all":
        parser.error("Supply a local archive per component")
    root.mkdir(parents=True,mode=0o700,exist_ok=True)
    failed=False
    for name in PACKAGES if args.component=="all" else (args.component,):
        try:
            install(root,name,args.archive)
            print(f"{name} {PACKAGES[name][0]} verified")
        except URLError as error:
            print(f"{name}: official download failed ({type(error.reason).__name__})")
            failed=True
        except (OSError,ValueError,RuntimeError) as error:
            print(f"{name}: installation rejected ({type(error).__name__})")
            failed=True
    if failed:
        raise SystemExit(1)


if __name__=="__main__":
    main()
