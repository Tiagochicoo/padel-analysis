"""From the saved slices of a video to the content of `match_data.json`.

The slices are read in order and never held together, so memory does not grow with the
pictures' detail. One tracker follows the players over the whole video, and contacts are
read on windows that overlap: neither depends on where the slices were cut.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from ..analytics.activity import activity_rallies, moving_times
from ..analytics.live_stats import volley_flags
from ..analytics.rally import WALLS, Rally, RallyContact
from ..contact.learned import CLASS_OF_ANSWER
from ..demo import learned_events
from ..rallies import ANSWER_OF_LABEL, strikers
from ..tracking.court_constraint import SLOT_NAMES, CourtSlotTracker

WINDOW = 1800
"""Frames whose contacts are decided together."""
CONTEXT = 90
"""Frames added on each side of a window: the contact network sees 30 each way."""
SAME_CONTACT = 4
"""Frames within which two windows may be reporting the same contact."""
BALL_SEEN = 0.8
"""Share of the frames between two strokes with the ball in sight, below which a missed
bounce is likely enough to leave the volley undecided. Provisional."""
COURT_MARGIN = 0.5
SURFACE = {"raquette": "racket", "sol": "floor", "verre": "glass", "grillage": "mesh",
           "filet": "net"}


@dataclass(frozen=True)
class FoundContact:
    """One contact, with what is needed to name its striker later."""

    frame: int
    kind: str  # raquette, sol, verre, grillage or filet
    pixel: tuple[float, float]
    box: np.ndarray | None
    point: tuple[float, float, float] | None
    confidence: float | None


@dataclass
class MatchResult:
    """Everything read from the slices, light enough for a whole match."""

    frames: list[int] = field(default_factory=list)
    positions: dict[str, dict[int, tuple[float, float]]] = field(default_factory=dict)
    ball: dict[int, tuple[float, float]] = field(default_factory=dict)
    contacts: list[FoundContact] = field(default_factory=list)
    strikes: dict[int, dict] = field(default_factory=dict)
    """The people and the tracker's assignment, at the frames of a stroke only."""


class _Remembering:
    """A contact model that keeps its last answer, to give each contact its score."""

    def __init__(self, model) -> None:
        self._model = model
        self.last = np.zeros((0, 5))

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        self.last = self._model.probabilities(features)
        return self.last

    def score(self, index: int, kind: str) -> float | None:
        """Return the score of that kind, None for a wall inferred against the network."""
        row = self.last[index]
        wanted = CLASS_OF_ANSWER[kind]
        return float(row[wanted]) if int(np.argmax(row)) == wanted else None


def tracked_frames(slices: Iterable[dict]) -> Iterator[tuple[int, dict]]:
    """Yield every frame in order, its players followed by a single tracker."""
    tracker = CourtSlotTracker()
    for analysis in slices:
        for index in sorted(analysis["frames"]):
            data = dict(analysis["frames"][index])
            observations = data.pop("observations")
            data["assignment"] = tracker.update(observations)
            data["positions"] = {
                slot: (float(observations[i].court_xy[0]), float(observations[i].court_xy[1]))
                for slot, i in data["assignment"].items()
            }
            yield index, data


def read_match(
    slices: Iterable[dict], start: int, size: tuple[int, int], calibration, model,
    window: int = WINDOW, context: int = CONTEXT,
) -> MatchResult:
    """Return the players, the ball and the contacts of a video from its slices.

    Args:
        slices: saved analyses in order, each frame holding its "observations".
        start: first frame analysed.
        size: (width, height) of the video.
        calibration: the calibration, or its points alone for a perfect lens.
    """
    result = MatchResult()
    model = _Remembering(model)
    held: dict[int, dict] = {}
    first = start  # of the window being filled

    def close(last: int) -> None:
        """Decide the contacts from `first` to `last`, with the context held around."""
        inside = [f for f in held if first - context <= f <= last + context]
        if not any(first <= f <= last for f in inside):
            return
        low, high = min(inside), max(inside)
        analysis = {"start": low, "stop": high, "size": size,
                    "frames": {f: held[f] for f in inside}}
        _, shown, events, _ = learned_events(analysis, calibration, model)
        for event in events:
            if not first <= event.frame <= last or event.frame not in held:
                continue
            kind = ANSWER_OF_LABEL[event.label]
            contact = FoundContact(
                event.frame, kind, event.pixel, event.box,
                None if event.point is None else tuple(float(v) for v in event.point),
                model.score(event.frame - low, kind))
            if _already_found(result.contacts, contact, first):
                continue
            result.contacts.append(contact)
            if kind == "raquette":
                result.strikes[event.frame] = {
                    key: held[event.frame][key] for key in ("people", "assignment")}
        for f in range(max(low, first), min(high, last) + 1):
            if shown.get(f) is not None:
                result.ball[f] = shown[f]

    for index, data in tracked_frames(slices):
        while index > first + window - 1 + context:
            close(first + window - 1)
            first += window
            for old in [f for f in held if f < first - context]:
                del held[old]
        held[index] = data
        result.frames.append(index)
        for slot, place in data["positions"].items():
            result.positions.setdefault(slot, {})[index] = place
    while held and first <= max(held):
        close(first + window - 1)
        first += window
    result.contacts.sort(key=lambda c: c.frame)
    return result


def _already_found(contacts: list[FoundContact], new: FoundContact, border: int) -> bool:
    """Return whether the window before `border` already reported this contact."""
    return any(c.frame < border and new.frame - c.frame <= SAME_CONTACT and c.kind == new.kind
               for c in contacts[-5:])


def slot_names(positions: dict[str, dict[int, tuple[float, float]]]) -> dict[str, str]:
    """Return the contract's name of each tracker slot, left being x < 0 as the camera sees it.

    The name is settled once for the video, from the median x of the two players of a
    half, so that it keeps following the same track when they swap sides.
    """
    names = {}
    for half in ("near", "far"):
        middle = {slot: float(np.median([x for x, _ in positions[slot].values()]))
                  for slot in SLOT_NAMES if slot.startswith(half) and positions.get(slot)}
        if len(middle) == 2:
            left, right = sorted(middle, key=middle.get)
            names |= {left: f"{half}_left", right: f"{half}_right"}
        else:
            names |= {slot: f"{half}_{'left' if x < 0 else 'right'}"
                      for slot, x in middle.items()}
    return names


def describe(result: MatchResult, fps: float, height: int) -> dict:
    """Return the measured part of the contract: quality, tracks, contacts and rallies."""
    names = slot_names(result.positions)
    who = strikers(result.strikes, [(c.frame, c.box, c.pixel) for c in result.contacts
                                    if c.kind == "raquette"])
    contacts = [
        {
            "id": f"c{number:05d}",
            "t": round(c.frame / fps, 4),
            "frame": c.frame,
            "surface": SURFACE[c.kind],
            "slot": names.get(who.get(c.frame)) if c.kind == "raquette" else None,
            "court_xy": _place(c, who.get(c.frame), result.positions),
            "is_volley": None,
            "confidence": None if c.confidence is None else round(c.confidence, 3),
        }
        for number, c in enumerate(result.contacts, 1)
    ]

    rallies = []
    if result.frames:
        last = max(result.frames)
        ball = [result.ball.get(f) for f in range(last + 1)]
        found = activity_rallies([(c.frame / fps, c.kind) for c in result.contacts],
                                 moving_times(ball, fps, height), fps)
        for number, rally in enumerate(found, 1):
            inside = [result.contacts[i] for i in rally.contacts]
            volleys = _volleys(inside, result.ball, fps)
            for i in rally.contacts:
                contacts[i]["is_volley"] = volleys.get(result.contacts[i].frame)
            rallies.append({
                "id": f"r{number:04d}",
                "start_s": round(rally.start, 4),
                "end_s": round(rally.end, 4),
                "contact_ids": [contacts[i]["id"] for i in rally.contacts],
                "method": "activity",
                "confidence": None,
            })

    count = len(result.frames)
    full = _frames_with_four(result.positions)
    return {
        "quality": {
            "frames_analysed": count,
            "four_players_share": round(full / count, 4) if count else None,
            "ball_visible_share": round(len(result.ball) / count, 4) if count else None,
        },
        "tracks": sorted(({
            "slot": names[slot],
            "t": [round(f / fps, 4) for f in sorted(track)],
            "xy": [[round(v, 3) for v in track[f]] for f in sorted(track)],
        } for slot, track in result.positions.items()), key=lambda t: t["slot"]),
        "contacts": contacts,
        "rallies": rallies,
    }


def _frames_with_four(positions: dict[str, dict]) -> int:
    if len(positions) < len(SLOT_NAMES):
        return 0
    return len(set.intersection(*(set(track) for track in positions.values())))


def _place(contact: FoundContact, slot: str | None, positions: dict) -> list[float] | None:
    """Return where a contact happened on the court plan: the striker's feet for a stroke.

    A ray read on the wrong surface can land far outside the cage: such a place is unknown.
    """
    if contact.kind == "raquette":
        place = positions.get(slot, {}).get(contact.frame)
        return None if place is None else [round(v, 3) for v in place]
    if contact.point is None:
        return None
    x, y = contact.point[:2]
    if not (abs(x) <= 5 + COURT_MARGIN and abs(y) <= 10 + COURT_MARGIN):
        return None
    return [round(x, 3), round(y, 3)]


def _volleys(contacts: list[FoundContact], ball: dict, fps: float) -> dict[int, bool | None]:
    """Return whether each stroke of a rally was a volley, None when it cannot be told.

    The rules want a bounce before a wall: a wall with no bounce means one was missed.
    """
    rally = Rally(contacts[0].frame, contacts[-1].frame, fps, tuple(
        RallyContact(c.frame, c.kind, c.point, None) for c in contacts))
    flags = volley_flags(rally)
    strikes = [c.frame for c in contacts if c.kind == "raquette"]
    walls = [c.frame for c in contacts if c.kind in WALLS]
    for before, after in pairwise(strikes):
        seen = sum(f in ball for f in range(before, after))
        wall = any(before < f < after for f in walls)
        if flags[after] and (wall or seen < BALL_SEEN * (after - before)):
            flags[after] = None
    return flags
