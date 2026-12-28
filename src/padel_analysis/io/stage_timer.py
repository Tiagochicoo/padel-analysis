"""Where the time of a run goes, stage by stage."""

import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager


class StageTimer:
    """Adds up the wall-clock seconds spent in each named stage."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}

    def add(self, stage: str, seconds: float) -> None:
        self.seconds[stage] = self.seconds.get(stage, 0.0) + seconds

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        began = time.perf_counter()
        try:
            yield
        finally:
            self.add(stage, time.perf_counter() - began)

    def over(self, stage: str, items: Iterable) -> Iterator:
        """Yield the items, counting only the time taken to produce them."""
        iterator = iter(items)
        while True:
            with self.measure(stage):
                try:
                    item = next(iterator)
                except StopIteration:
                    return
            yield item
