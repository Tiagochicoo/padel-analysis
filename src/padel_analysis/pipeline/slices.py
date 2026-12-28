"""The expensive pass over a video, cut into slices saved as soon as they are finished.

A slice is only reused by a run with the same fingerprint: same video, calibration,
detection weights and settings.
"""

import fcntl
import hashlib
import json
import pickle
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..io.atomic import write_bytes_atomically, write_json_atomically

FORMAT = 1
"""To increase whenever the detection pass or the content of a slice changes."""


class OtherRun(Exception):
    """The folder holds slices of a different run, or is in use by one."""


def sha256_of(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def slice_ranges(start: int, frames: int, size: int) -> list[tuple[int, int]]:
    """Return the (first frame, number of frames) of each slice."""
    return [(first, min(size, start + frames - first))
            for first in range(start, start + frames, size)]


@dataclass(frozen=True)
class SliceStore:
    """The slices of one run, in one folder."""

    folder: Path
    fingerprint: dict

    @property
    def _state(self) -> Path:
        return self.folder / "state.json"

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Hold the folder, so that two runs never write to it at once."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / "lock").open("w") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise OtherRun(f"another run is using {self.folder}") from exc
            yield

    def open(self, restart: bool = False) -> None:
        """Claim the folder for this fingerprint.

        Args:
            restart: discard the slices of a different run instead of refusing them.

        Raises:
            OtherRun: when the folder holds slices of a different run.
        """
        differences = self._differences()
        if differences and not restart:
            raise OtherRun(f"{self.folder} holds slices made with another "
                           + ", ".join(differences) + "; --restart discards them")
        if differences or restart:
            for path in self.folder.glob("slice_*.pkl"):
                path.unlink()
        write_json_atomically(self._state, self.fingerprint, indent=2)

    def _differences(self) -> list[str]:
        if not self._state.exists():
            return ["run (state.json is missing)"] if any(self.folder.glob("slice_*.pkl")) else []
        try:
            saved = json.loads(self._state.read_text(encoding="utf-8"))
        except ValueError:
            return ["run (state.json is unreadable)"]
        return [key for key in sorted({*saved, *self.fingerprint})
                if saved.get(key) != self.fingerprint.get(key)]

    def path(self, start: int) -> Path:
        return self.folder / f"slice_{start:08d}.pkl"

    def save(self, start: int, analysis: dict) -> None:
        write_bytes_atomically(self.path(start), pickle.dumps(
            {"fingerprint": self.fingerprint, "analysis": analysis},
            protocol=pickle.HIGHEST_PROTOCOL))

    def load(self, start: int) -> dict | None:
        """Return a finished slice, or None when it is absent, damaged or of another run."""
        try:
            saved = pickle.loads(self.path(start).read_bytes())
            if saved["fingerprint"] == self.fingerprint:
                return saved["analysis"]
        except FileNotFoundError:
            pass
        except Exception:  # noqa: BLE001 - a damaged pickle may raise anything
            pass
        return None
