"""Finding rallies on a fixed club camera: no scoreboard, no broadcast cuts.

A rally is a run of ball contacts without a long silence. Every threshold is
PROVISIONAL: none was measured, because no club footage has been annotated yet. Known
faults: a server bouncing the ball opens the rally early, and a point decided by a
single detected stroke is left out.
"""

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

RACKET = "raquette"


@dataclass(frozen=True)
class ActivityRules:
    """When contacts belong together; times in seconds."""

    silence: float = 2.5
    """Contacts closer than this belong to one rally."""
    moving_silence: float = 5.0
    """And up to this when the ball is seen moving in between: a contact was missed."""
    moving_share: float = 0.6
    """Share of the silence during which the ball must be seen moving."""
    min_strikes: int = 2
    min_duration: float = 1.0
    ball_speed: float = 0.15
    """Picture heights per second above which the ball is moving."""


@dataclass(frozen=True)
class ActivityRally:
    """One rally, from its first contact to its last."""

    start: float
    end: float
    contacts: tuple[int, ...]  # indices into the contacts given


def moving_times(
    ball: Sequence[tuple[float, float] | None], fps: float, height: float,
    rules: ActivityRules = ActivityRules(),
) -> list[float]:
    """Return the instants when the ball is seen moving, from its pixel in each frame.

    The speed is read over a tenth of a second, longer than the jitter of a still ball.
    """
    span = max(1, round(fps / 10))
    least = rules.ball_speed * height * span / fps
    times = []
    for index in range(span, len(ball)):
        now, before = ball[index], ball[index - span]
        if now is None or before is None:
            continue
        if (now[0] - before[0]) ** 2 + (now[1] - before[1]) ** 2 >= least**2:
            times.append(index / fps)
    return times


def activity_rallies(
    contacts: Sequence[tuple[float, str]], moving: Sequence[float], fps: float,
    rules: ActivityRules = ActivityRules(),
) -> list[ActivityRally]:
    """Return the rallies the contacts and the moving ball draw.

    Args:
        contacts: (seconds, surface) of each contact, in any order.
        moving: the sorted instants when the ball is seen moving, one per frame.
        fps: frames per second behind `moving`.
    """
    order = sorted(range(len(contacts)), key=lambda i: contacts[i][0])
    if not order:
        return []

    def together(before: float, after: float) -> bool:
        silence = after - before
        if silence <= rules.silence:
            return True
        if silence > rules.moving_silence:
            return False
        seen = bisect_right(moving, after) - bisect_left(moving, before)
        return seen / (silence * fps) >= rules.moving_share

    groups = [[order[0]]]
    for first, second in pairwise(order):
        if together(contacts[first][0], contacts[second][0]):
            groups[-1].append(second)
        else:
            groups.append([second])

    rallies = []
    for group in groups:
        start, end = contacts[group[0]][0], contacts[group[-1]][0]
        strikes = sum(contacts[i][1] == RACKET for i in group)
        if strikes >= rules.min_strikes and end - start >= rules.min_duration:
            rallies.append(ActivityRally(start, end, tuple(group)))
    return rallies
