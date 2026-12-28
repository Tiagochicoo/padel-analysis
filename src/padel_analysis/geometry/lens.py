"""Lens distortion, between the picture as filmed and the one a perfect lens would give.

Everything else in `geometry` assumes straight lines stay straight. The projector and the
camera pose therefore work on ideal pixels, and convert at their borders with a `Lens`.
"""

from dataclasses import dataclass

import cv2
import numpy as np

BROWN, FISHEYE = "brown", "fisheye"
COEFFICIENTS = {BROWN: ("k1", "k2", "p1", "p2"), FISHEYE: ("k1", "k2", "k3", "k4")}
_PRECISE = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-12)
MAX_ROUND_TRIP = 0.5
"""Pixels lost by undistorting then distorting, above which a model cannot be inverted."""


@dataclass(frozen=True)
class Lens:
    """The intrinsics and distortion of a camera, as OpenCV's calibration gives them.

    `brown` is the usual radial and tangential model of `cv2.calibrateCamera`, `fisheye`
    the one of `cv2.fisheye.calibrate`: their coefficients are not interchangeable.
    """

    model: str
    focal: tuple[float, float]
    centre: tuple[float, float]
    coefficients: tuple[float, float, float, float]
    size: tuple[int, int] | None = None
    """(width, height) the lens was measured at, when known."""

    def __post_init__(self) -> None:
        if self.model not in COEFFICIENTS:
            raise ValueError(f"unknown lens model {self.model!r}, not one of "
                             + ", ".join(COEFFICIENTS))
        if len(self.focal) != 2 or len(self.centre) != 2 or len(self.coefficients) != 4:
            raise ValueError("a lens needs two focal lengths, a centre and four coefficients")
        if not np.isfinite([*self.focal, *self.centre, *self.coefficients]).all():
            raise ValueError("a lens parameter is not a finite number")
        if min(self.focal) <= 0:
            raise ValueError("a focal length must be positive")

    @property
    def intrinsics(self) -> np.ndarray:
        """The camera matrix, shared by the filmed pixels and the ideal ones."""
        return np.array([[self.focal[0], 0.0, self.centre[0]],
                         [0.0, self.focal[1], self.centre[1]],
                         [0.0, 0.0, 1.0]])

    def undistort(self, pixels: np.ndarray) -> np.ndarray:
        """Return where a perfect lens would have shown these filmed pixels."""
        points = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
        if not len(points):
            return points.reshape(-1, 2)
        matrix, values = self.intrinsics, np.array(self.coefficients)
        if self.model == FISHEYE:
            ideal = cv2.fisheye.undistortPoints(points, matrix, values, None, matrix,
                                                None, _PRECISE)
        else:
            ideal = cv2.undistortPointsIter(points, matrix, values, None, matrix, _PRECISE)
        return ideal.reshape(-1, 2)

    def distort(self, pixels: np.ndarray) -> np.ndarray:
        """Return where this lens shows the ideal pixels."""
        points = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        if not len(points):
            return points
        rays = (points - self.centre) / self.focal
        values = np.array(self.coefficients)
        if self.model == FISHEYE:
            return cv2.fisheye.distortPoints(rays.reshape(-1, 1, 2), self.intrinsics,
                                             values).reshape(-1, 2)
        solid = np.column_stack([rays, np.ones(len(rays))]).reshape(-1, 1, 3)
        filmed, _ = cv2.projectPoints(solid, np.zeros(3), np.zeros(3), self.intrinsics, values)
        return filmed.reshape(-1, 2)

    def check(self, size: tuple[int, int]) -> None:
        """Make sure the model holds over a whole picture.

        Raises:
            ValueError: when it was measured at another size, or folds the picture on
                itself, which strong coefficients do away from the centre.
        """
        if self.size is not None and tuple(self.size) != tuple(size):
            raise ValueError(f"the lens was measured at {self.size[0]}x{self.size[1]} and the "
                             f"video is {size[0]}x{size[1]}")
        xs, ys = np.meshgrid(np.linspace(0, size[0], 17), np.linspace(0, size[1], 10))
        grid = np.column_stack([xs.ravel(), ys.ravel()])
        gaps = np.linalg.norm(self.distort(self.undistort(grid)) - grid, axis=1)
        if not (gaps <= MAX_ROUND_TRIP).all():
            raise ValueError("the lens distortion cannot be undone over the whole picture: "
                             "check its coefficients and its model")

    def to_json(self) -> dict:
        payload = {"model": self.model, "focal": list(self.focal), "centre": list(self.centre),
                   **dict(zip(COEFFICIENTS[self.model], self.coefficients, strict=True))}
        if self.size is not None:
            payload["size"] = list(self.size)
        return payload

    @classmethod
    def from_json(cls, payload: dict) -> "Lens":
        """Read the `lens` entry of a calibration file; a missing coefficient is zero.

        Raises:
            ValueError: on an unknown model or name, rather than ignoring a coefficient.
            KeyError: when the focal lengths or the centre are missing.
        """
        model = payload.get("model", BROWN)
        names = COEFFICIENTS.get(model, ())
        unknown = set(payload) - {"model", "focal", "centre", "size", *names}
        if names and unknown:
            raise ValueError(f"a {model} lens has no " + ", ".join(sorted(unknown)))
        size = payload.get("size")
        return cls(model, tuple(float(v) for v in payload["focal"]),
                   tuple(float(v) for v in payload["centre"]),
                   tuple(float(payload.get(name, 0.0)) for name in names),
                   None if size is None else tuple(int(v) for v in size))
