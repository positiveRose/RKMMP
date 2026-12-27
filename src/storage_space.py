"""Disk budgets use actual storage volumes. A shared floor is charged only once."""
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import tempfile

MIB = 1024**2
DEFAULT_RESERVE = 2048 * MIB
SYSTEM_WARNING = 5 * 1024**3


class SpaceError(RuntimeError):
    """Only fixed diagnostic categories are exposed to callers."""


@dataclass(frozen=True)
class Requirement:
    path: Path
    reserve: int
    additional: int = 0

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.reserve, self.additional)):
            raise ValueError("Invalid byte budget")


def volume(path):
    path = Path(path).resolve(strict=True)
    if os.name != "nt":
        return path.stat().st_dev
    import ctypes
    from ctypes import wintypes

    # A volume mounted below a drive letter can have a different capacity.
    get_volume = ctypes.WinDLL("kernel32", use_last_error=True).GetVolumePathNameW
    get_volume.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    get_volume.restype = wintypes.BOOL
    mount = ctypes.create_unicode_buffer(32768)
    if not get_volume(str(path), mount, len(mount)):
        raise OSError("Volume lookup failed")
    return mount.value.casefold()


def check_space(*requirements, identify=volume, available=None):
    """Check all write targets, adding allocations and taking the highest floor per volume."""
    if not requirements:
        raise ValueError("Missing storage targets")
    if available is None:
        available = lambda path: shutil.disk_usage(path).free
    budgets = {}
    try:
        for item in requirements:
            key = identify(item.path)
            if key is None:
                raise SpaceError("Storage volume unavailable")
            path, floor, total = budgets.get(key, (item.path, 0, 0))
            budgets[key] = (path, max(floor, item.reserve), total + item.additional)
        for path, floor, total in budgets.values():
            free = available(path)
            if type(free) is not int or free < 0:
                raise SpaceError("Storage capacity unavailable")
            if free < floor + total:
                raise SpaceError("Insufficient storage space")
    except (OSError, ValueError, RuntimeError) as error:
        if isinstance(error, SpaceError):
            raise
        raise SpaceError("Storage capacity unavailable") from None


def temporary_storage():
    try:
        return Requirement(Path(tempfile.gettempdir()), DEFAULT_RESERVE)
    except OSError:
        raise SpaceError("Temporary storage unavailable") from None


def system_warning():
    if os.name != "nt":
        return None
    try:
        if shutil.disk_usage(Path(os.environ["SystemRoot"])).free < SYSTEM_WARNING:
            return "System volume below 5 GiB. Check Windows free space."
    except (OSError, KeyError):
        return "System volume capacity unavailable"
    return None
