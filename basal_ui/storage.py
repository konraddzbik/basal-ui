"""Shared settings-file locking and private atomic-write primitives."""

import functools
import os
import secrets
import threading
from pathlib import Path

SETTINGS_PATH = Path(os.environ.get("BASAL_UI_CONFIG", "~/.config/basal-ui/settings.json")).expanduser()
_LOCK = threading.RLock()
_LOCK_STATE = threading.local()


def _settings_path():
    return Path(os.environ.get("BASAL_UI_CONFIG", SETTINGS_PATH)).expanduser()


def locked(fn):
    """Run a function under the reentrant thread and settings-file process lock."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _LOCK:
            depth = getattr(_LOCK_STATE, "depth", 0)
            if depth:
                _LOCK_STATE.depth = depth + 1
                try:
                    return fn(*args, **kwargs)
                finally:
                    _LOCK_STATE.depth -= 1
            path = _settings_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
            try:
                if os.name == "posix":
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_EX)
                elif os.name == "nt":
                    import msvcrt

                    if os.fstat(fd).st_size == 0:
                        os.write(fd, b"\0")
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                _LOCK_STATE.depth = 1
                try:
                    return fn(*args, **kwargs)
                finally:
                    _LOCK_STATE.depth = 0
                    if os.name == "posix":
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    elif os.name == "nt":
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            finally:
                os.close(fd)

    return wrapper


def write_private(path: Path, text: str) -> None:
    """Atomically replace a file with owner-only text, syncing file and directory where supported."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    for _ in range(10):
        tmp = path.with_name(f".{path.name}.{secrets.token_hex(16)}.tmp")
        try:
            fd = os.open(tmp, flags, 0o600)
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError("Could not create a unique private temporary file")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        try:
            if hasattr(os, "O_DIRECTORY"):
                directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        except OSError:
            pass
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def sibling(suffix: str, settings_path: Path | None = None) -> Path:
    """Return a sibling of the configured settings file with the supplied suffix."""
    path = settings_path if settings_path is not None else _settings_path()
    return path.with_name(f"{path.stem}.{suffix}")
