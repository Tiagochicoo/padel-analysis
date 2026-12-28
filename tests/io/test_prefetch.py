import threading
import time

import pytest

from padel_analysis.io.prefetch import prefetched


def test_items_come_in_order_from_another_thread():
    names = []

    def items():
        for i in range(20):
            names.append(threading.current_thread().name)
            yield i

    with prefetched(items(), 3) as ahead:
        assert list(ahead) == list(range(20))
    assert set(names) == {"prefetch"}


def test_never_more_items_are_held_than_asked():
    made = []

    def items():
        for i in range(50):
            made.append(i)
            yield i

    with prefetched(items(), 2) as ahead:
        for item in ahead:
            time.sleep(0.002)
            # two waiting, one the producer holds, one just handed over
            assert len(made) <= item + 4


def test_a_failure_arrives_after_the_items_before_it():
    def items():
        yield 1
        raise OSError("unreadable frame")

    seen = []
    with prefetched(items(), 4) as ahead, pytest.raises(OSError, match="unreadable frame"):
        for item in ahead:
            seen.append(item)
    assert seen == [1]


def test_leaving_early_stops_the_producer():
    before = threading.active_count()
    with pytest.raises(KeyboardInterrupt), prefetched(iter(range(10**9)), 2) as ahead:
        next(ahead)
        raise KeyboardInterrupt
    assert threading.active_count() == before


def test_two_stages_can_follow_each_other_and_stop_together():
    before = threading.active_count()
    with prefetched(range(10**9), 2) as first, prefetched((i * 2 for i in first), 2) as second:
        assert [next(second) for _ in range(5)] == [0, 2, 4, 6, 8]
    assert threading.active_count() == before

    def broken():
        yield 1
        raise OSError("unreadable frame")

    with prefetched(broken(), 2) as first, prefetched((i for i in first), 2) as second:
        assert next(second) == 1
        with pytest.raises(OSError, match="unreadable frame"):
            next(second)
