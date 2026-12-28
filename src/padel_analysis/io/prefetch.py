"""Producing items in another thread, a few in advance and never more."""

import queue
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager


@contextmanager
def prefetched(items: Iterable, depth: int) -> Iterator[Iterator]:
    """Give the same items in the same order, computed ahead of their use.

    OpenCV and PyTorch release the interpreter while they work, so the caller goes on
    meanwhile. An exception of the producer is raised to the caller at its place in the
    order. On leaving, the producer is stopped and waited for: whatever it reads from can
    then be closed.

    Args:
        depth: how many finished items may wait, which bounds the memory.
    """
    ready: queue.Queue = queue.Queue(maxsize=depth)
    stop = threading.Event()
    end = object()

    def give(item) -> bool:
        while not stop.is_set():
            try:
                ready.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def produce() -> None:
        try:
            for item in items:
                if not give((item, None)):
                    return
            give((end, None))
        except BaseException as exc:  # noqa: BLE001 - raised again in the caller's thread
            give((end, exc))

    def consume() -> Iterator:
        while True:
            item, failure = ready.get()
            if failure is not None:
                raise failure
            if item is end:
                return
            yield item

    thread = threading.Thread(target=produce, name="prefetch", daemon=True)
    thread.start()
    try:
        yield consume()
    finally:
        stop.set()
        thread.join()
