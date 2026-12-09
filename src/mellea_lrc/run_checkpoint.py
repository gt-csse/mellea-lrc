"""Filesystem operations for one native run's checkpoint and process owner."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator


class RunError(RuntimeError):
    """A native run cannot start, publish, or resume safely."""


def sync_directory(path: Path) -> None:
    if os.name == "posix":
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def write_checkpoint(path: Path, data: bytes, *, replace: bool = True) -> None:
    """Publish a flushed snapshot atomically, with an optional no-overwrite guard."""
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            temporary.replace(path)
        else:
            os.link(temporary, path)
        sync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def own_run(directory: Path) -> Iterator[None]:
    """Acquire a nonblocking process lock that the OS releases after a crash."""
    with (directory / "owner.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                if not stream.seek(0, os.SEEK_END):
                    stream.write(b"\0")
                    stream.flush()
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as exc:
            raise RunError(f"Native run is already active: {directory}") from exc
        yield
