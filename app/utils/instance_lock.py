"""Cross-process single-instance OS lock so only one engine copy runs at a time."""

from __future__ import annotations

import os
from pathlib import Path

from app.config import BASE_DIR


DEFAULT_API_LOCK = BASE_DIR / "data" / "state" / "engine_api.lock"
DEFAULT_WATCHDOG_LOCK = BASE_DIR / "data" / "state" / "engine_watchdog.lock"


class InstanceLock:
    """Exclusive non-blocking OS file lock held open for the process lifetime."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fd: int | None = None

    def acquire(self) -> bool:
        """Return True when this process acquired the lock, False if already held."""
        if self._fd is not None:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_CREAT | os.O_RDWR, 0o666)
        try:
            _lock_fd(fd)
        except OSError:
            os.close(fd)
            return False
        self._fd = fd
        try:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, str(os.getpid()).encode("ascii"))
        except OSError:
            pass
        return True

    def release(self) -> None:
        """Release the OS lock cleanly on shutdown."""
        if self._fd is None:
            return
        try:
            _unlock_fd(self._fd)
        except OSError:
            pass
        try:
            os.close(self._fd)
        finally:
            self._fd = None

    def __enter__(self) -> InstanceLock:
        if not self.acquire():
            pid = read_lock_pid(self.path)
            raise RuntimeError(
                f"Another instance already holds {self.path}"
                + (f" (PID {pid})" if pid else "")
            )
        return self

    def __exit__(self, *_exc) -> None:
        self.release()


def read_lock_pid(path: Path) -> str:
    """Best-effort read of the PID recorded in a lock file."""
    try:
        return Path(path).read_text(encoding="ascii").strip()
    except OSError:
        return ""


def _lock_fd(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        # Lock a dedicated byte offset (128) so external readers can still read the PID at offset 0.
        os.lseek(fd, 128, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_fd(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 128, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)
