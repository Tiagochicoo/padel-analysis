"""Writing a file so that a crash never leaves it half-written.

Writing in place truncates the file before filling it. Here the new content is
published only once it is complete and on the disk.
"""

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import IO


def write_json_atomically(path: str | Path, payload: object, indent: int | None = None) -> None:
    """Write `payload` as JSON to `path`, replacing the previous file in one step.

    A failure leaves the previous file untouched and no temporary file behind.
    """
    _publish(Path(path), lambda handle: json.dump(payload, handle, indent=indent),
             mode="w", encoding="utf-8")


def write_bytes_atomically(path: str | Path, payload: bytes) -> None:
    """Write `payload` to `path` under the same guarantee."""
    _publish(Path(path), lambda handle: handle.write(payload), mode="wb")


def _publish(target: Path, write: Callable[[IO], object], **opening) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=target.parent, prefix=f"{target.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, **opening) as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
