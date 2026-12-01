"""Coordinate local SQLite writers across SDK and Agent Server processes."""

import errno
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from threading import Condition

from research_assistant.policy import ExecutionStopped


class WriterQueue:
    """Admit local writers in arrival order within the original lock deadline."""

    def __init__(self) -> None:
        """Create an independent queue for one canonical ledger path."""
        self._condition = Condition()
        self._waiting: deque[object] = deque()

    @contextmanager
    def acquire(self, deadline: float) -> Iterator[None]:
        """Prevent frequent heartbeat writers from overtaking queued work."""
        ticket = object()
        with self._condition:
            self._waiting.append(ticket)
            try:
                while self._waiting[0] is not ticket:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ExecutionStopped("ledger_busy")
                    self._condition.wait(remaining)
                if time.monotonic() >= deadline:
                    raise ExecutionStopped("ledger_busy")
            except BaseException:
                self._waiting.remove(ticket)
                self._condition.notify_all()
                raise
        try:
            yield
        finally:
            with self._condition:
                self._waiting.popleft()
                self._condition.notify_all()


@cache
def _flock_command() -> str:
    command = shutil.which("flock")
    if command is None:
        raise ExecutionStopped("ledger_lock_unavailable")
    return command


def _linux_acquire(descriptor: int, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ExecutionStopped("ledger_busy")
    # Descriptor mode shares the open-file-description lock with this process.
    # The small util-linux helper supplies a bounded blocking flock, avoiding
    # polling starvation on the WSL mount. It exits before transaction code runs.
    try:
        result = subprocess.run(
            [_flock_command(), "-x", "-w", str(remaining), "-E", "75", str(descriptor)],
            pass_fds=(descriptor,),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=remaining,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise ExecutionStopped("ledger_busy") from None
    if result.returncode:
        reason = "ledger_busy" if result.returncode == 75 else "ledger_lock_unavailable"
        raise ExecutionStopped(reason)


def _lock(descriptor: int, *, release: bool = False) -> None:
    if sys.platform == "win32":
        import msvcrt

        os.lseek(descriptor, 0, os.SEEK_SET)
        mode = msvcrt.LK_UNLCK if release else msvcrt.LK_NBLCK
        msvcrt.locking(descriptor, mode, 1)
    else:
        import fcntl

        mode = fcntl.LOCK_UN if release else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.flock(descriptor, mode)


def _acquire(descriptor: int, deadline: float) -> None:
    if sys.platform == "linux":
        _linux_acquire(descriptor, deadline)
        return
    while True:
        try:
            _lock(descriptor)
            return
        except OSError as error:
            if error.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ExecutionStopped("ledger_busy") from None
            time.sleep(min(0.01, remaining))


@contextmanager
def process_writer(path: Path, *, deadline: float) -> Iterator[None]:
    """Bound writer admission and release ownership automatically on process exit.

    The stable sidecar must never be unlinked: replacing its inode would let
    different processes hold independent locks for the same database.
    """
    descriptor = os.open(str(path) + ".writer.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        _acquire(descriptor, deadline)
        try:
            yield
        finally:
            _lock(descriptor, release=True)
    finally:
        os.close(descriptor)
