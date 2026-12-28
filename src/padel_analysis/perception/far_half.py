"""A closer look at the far half of the court, for cameras that show its players small.

A camera at the end of the court with a wide lens shows the far players a third the size of
the near ones, too small for the pose network. The far half is then cut out of the picture,
enlarged and read a second time. Everything here follows from the calibration.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..geometry.calibration import Calibration
from ..geometry.camera import pose_from_calibration
from ..geometry.court import Court
from .interpolate import overlaps
from .pose_detector import PersonDetection, PoseDetector

CROP_WIDTH = 1280
"""Width at which the network reads the enlarged part."""
CROP_HEIGHTS = (448, 576, 736)
"""Heights it is read at. A few fixed shapes, not one per court: compiled engines are tied to
a shape."""
PLAYER = 1.75
REACH = 2.2
"""Metres above the ground to keep in the picture, a raised arm included."""
AROUND = 0.05
"""Room left around the far half, as a share of its width: the calibration is not exact."""
SMALL = 80.0
"""Height in pixels, as the pose network sees it, under which a player standing at the back of
the far half is looked for again. Broadcast cameras show them above 100. Provisional: set from
a few cameras only."""
MARGIN = 0.8
"""Metres outside the lines still taken for the court, as in the tracker."""
BEFORE_NET = 0.5
LEAST_CONFIDENCE = 0.1
"""Lower than for the whole picture: only people standing in the far half are kept."""
SAME_PERSON = 0.5
MOSTLY_INSIDE = 0.8
TOUCHING = 3.0


@dataclass(frozen=True)
class FarHalf:
    """The part of the picture to enlarge, and the shape it is read at."""

    left: int
    top: int
    right: int
    bottom: int
    shape: tuple[int, int]
    """(height, width) for the network."""
    picture: tuple[int, int]
    """(width, height) of the whole picture."""

    def cut(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.top:self.bottom, self.left:self.right]

    def moved_back(self, people: list[PersonDetection]) -> list[PersonDetection]:
        """Return people found in the cut part at their place in the whole picture."""
        shift = np.array([self.left, self.top], dtype=np.float64)
        moved = []
        for person in people:
            joints = person.keypoints.copy()
            joints[:, :2] += shift
            moved.append(PersonDetection(person.bbox + np.tile(shift, 2), person.confidence,
                                         joints))
        return moved

    def cuts_through(self, box: np.ndarray) -> bool:
        """Return whether a box stops at an edge of the part that the picture goes beyond."""
        width, height = self.picture
        return bool((self.left > 0 and box[0] <= self.left + TOUCHING)
                    or (self.top > 0 and box[1] <= self.top + TOUCHING)
                    or (self.right < width and box[2] >= self.right - TOUCHING)
                    or (self.bottom < height and box[3] >= self.bottom - TOUCHING))


def far_player_height(calibration: Calibration, size: tuple[int, int], imgsz: int) -> float:
    """Return how tall, in the network's pixels, a player at the back of the far half is."""
    feet, head = pose_from_calibration(calibration, size).project(
        [[0.0, Court().half_length, 0.0], [0.0, Court().half_length, PLAYER]])
    return float(np.linalg.norm(head - feet)) * imgsz / max(size)


def far_half(calibration: Calibration, size: tuple[int, int]) -> FarHalf | None:
    """Return the part of the picture that holds the far players, or None if it shows none.

    Args:
        size: (width, height) of the picture.
    """
    court, (width, height) = Court(), size
    pose = pose_from_calibration(calibration, size)
    # points all over the volume, not its corners alone: a lens bends its edges
    volume = np.stack(np.meshgrid(
        np.linspace(-court.half_width, court.half_width, 11),
        np.linspace(0.0, court.half_length, 11), np.linspace(0.0, REACH, 3)), -1).reshape(-1, 3)
    depth = (volume @ pose.rotation.T + pose.translation)[:, 2]
    seen = pose.project(volume[depth > 0.1]) if (depth > 0.1).any() else np.zeros((0, 2))
    if not len(seen) or not np.isfinite(seen).all():
        return None
    low, high = seen.min(0), seen.max(0)
    room = AROUND * (high[0] - low[0])
    low, high = np.maximum(low - room, 0.0), np.minimum(high + room, (width, height))
    wide, tall = high - low
    if wide < 32 or tall < 32:
        return None
    shape = (next((h for h in CROP_HEIGHTS if h * wide >= tall * CROP_WIDTH), CROP_HEIGHTS[-1]),
             CROP_WIDTH)
    # grown to the proportions of that shape, around the same centre, within the picture
    ratio = shape[1] / shape[0]
    wanted = np.minimum([max(wide, tall * ratio), max(tall, wide / ratio)], (width, height))
    corner = np.clip((low + high - wanted) / 2, 0.0, np.array([width, height]) - wanted)
    left, top = (int(v) for v in np.floor(corner))
    right, bottom = (int(v) for v in np.minimum(np.ceil(corner + wanted), (width, height)))
    return FarHalf(left, top, right, bottom, shape, (width, height))


def merged(whole: list[PersonDetection], closer: list[PersonDetection], part: FarHalf,
           calibration: Calibration, strategy) -> list[PersonDetection]:
    """Return the people of the whole picture, completed and refined by the closer look.

    Of the closer look, only people standing in the far half are kept, and nobody cut by its
    edge: near players reach into it. They replace the same people seen in the whole picture,
    whose joints are less precise.

    Args:
        closer: people found in the enlarged part, at their place in the whole picture.
        strategy: gives the point where a person meets the ground.
    """
    court = Court()
    kept = []
    for person in closer:
        x, y = calibration.projector.image_to_court(strategy(person)[0].reshape(1, 2))[0]
        if (abs(x) <= court.half_width + MARGIN and -BEFORE_NET <= y <= court.half_length + MARGIN
                and not part.cuts_through(person.bbox)):
            kept.append(person)
    if not kept or not whole:
        return [*whole, *kept]
    first, second = (np.array([p.bbox for p in people]) for people in (whole, kept))
    same = (overlaps(first, second) >= SAME_PERSON) | (_inside(first, second) >= MOSTLY_INSIDE)
    return [p for p, seen_again in zip(whole, same.any(1), strict=True) if not seen_again] + kept


class CloserLook:
    """A pose detector that reads the far half a second time, enlarged.

    It has the `prepare` and `submit` of a `PoseDetector`, and can stand in for one.
    """

    def __init__(self, detector: PoseDetector, part: FarHalf, calibration: Calibration,
                 strategy) -> None:
        self._detector, self._part = detector, part
        self._calibration, self._strategy = calibration, strategy

    def prepare(self, frame: np.ndarray):
        return (self._detector.prepare(frame),
                self._detector.prepare(self._part.cut(frame), self._part.shape))

    def submit(self, prepared) -> Callable[[], list[PersonDetection]]:
        whole = self._detector.submit(prepared[0])
        closer = self._detector.submit(prepared[1], LEAST_CONFIDENCE)
        return lambda: merged(whole(), self._part.moved_back(closer()), self._part,
                              self._calibration, self._strategy)


def _inside(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the share of each first box covered by each second one."""
    low = np.maximum(first[:, None, :2], second[None, :, :2])
    high = np.minimum(first[:, None, 2:], second[None, :, 2:])
    shared = np.clip(high - low, 0.0, None).prod(-1)
    return shared / np.maximum((first[:, 2:] - first[:, :2]).prod(-1), 1e-9)[:, None]
