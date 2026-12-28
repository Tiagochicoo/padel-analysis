"""Whether a calibration can be trusted for a video, before hours are spent on it.

A point clicked off the screen was extrapolated, not seen: it constrains the fit with
no evidence. Nothing is refitted here; lens distortion is only modelled when the
calibration says so.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .calibration import Calibration, CalibrationPoint, calibration_from_points
from .camera import pose_from_calibration

MIN_VISIBLE_GROUND = 6
"""Visible ground points needed among those fitted. Four determine a homography exactly
and hide any mistake; provisional."""
MAX_GROUND_ERROR = 8.0
MAX_POSE_ERROR = 15.0
"""Pixels above which a warning is given, on a 1080-line picture. Provisional."""


@dataclass(frozen=True)
class CalibrationCheck:
    """What the calibration is made of, and how well it reprojects."""

    points_used: int
    """Points the ground plane or the camera pose is fitted on; control points excluded."""
    points_off_screen: int
    """Among the points used, those outside the picture."""
    visible_ground: int
    """Among the points used, those on the ground and inside the picture."""
    ground_error_px: float | None
    """Root mean square over the visible ground control points, or over the fitted ones
    when there is no control point. None when it cannot be measured."""
    pose_error_px: float
    """Root mean square of the camera pose over every visible point."""
    warnings: tuple[str, ...]

    @property
    def enough_points(self) -> bool:
        return self.visible_ground >= MIN_VISIBLE_GROUND


def check_calibration(
    calibration: Calibration | Sequence[CalibrationPoint], image_size: tuple[int, int]
) -> CalibrationCheck:
    """Check a calibration against the size of the video it will be used on.

    Raises:
        ValueError: when no ground plane or no camera pose can be fitted, or when the lens does
            not fit the video.
    """
    width, height = image_size
    known = isinstance(calibration, Calibration)
    points = calibration.points if known else list(calibration)
    if not all(np.isfinite([*p.image_xy, *p.court_xyz]).all() for p in points):
        raise ValueError("a calibration point is not a finite number")

    def visible(point: CalibrationPoint) -> bool:
        x, y = point.image_xy
        return 0 <= x < width and 0 <= y < height

    if not known:
        calibration = calibration_from_points(points)
    if calibration.lens is not None:
        calibration.lens.check(image_size)
    projector = calibration.projector
    pose = pose_from_calibration(calibration, image_size)
    if not (np.isfinite(pose.translation).all() and np.isfinite(pose.rotation).all()):
        raise ValueError("camera pose could not be estimated from these points")

    used = [p for p in points if not p.is_control]
    hidden = [p for p in used if not visible(p)]
    ground = [p for p in used if p.height == 0.0 and visible(p)]
    control = [p for p in points if p.is_control and p.height == 0.0 and visible(p)]
    warnings = []
    if hidden:
        warnings.append(f"{len(hidden)} of {len(used)} calibration points are off screen: "
                        + ", ".join(p.name for p in hidden))
    if len(ground) < MIN_VISIBLE_GROUND:
        warnings.append(f"only {len(ground)} fitted ground points are visible, "
                        f"{MIN_VISIBLE_GROUND} are needed")

    error = None
    measured_on = control
    if not control:
        warnings.append("no visible control point: the reprojection error is not independent")
        # four points fit exactly, whatever their mistakes
        measured_on = ground if len(ground) > 4 else []
    if measured_on:
        error = projector.reprojection_error(
            np.array([p.court_xy for p in measured_on], dtype=np.float64),
            np.array([p.image_xy for p in measured_on], dtype=np.float64),
        ).rmse_pixels
        if not np.isfinite(error):
            raise ValueError("the ground plane does not reproject to finite pixels")

    seen = [p for p in points if visible(p)]
    pose_error = float("nan")
    if seen:
        gaps = pose.project([p.court_xyz for p in seen]) - np.array([p.image_xy for p in seen])
        pose_error = float(np.sqrt((gaps**2).sum(axis=1).mean()))
    scale = height / 1080
    if error is not None and error > MAX_GROUND_ERROR * scale:
        warnings.append(f"ground reprojection error is {error:.1f} px: positions are doubtful")
    if not pose_error <= MAX_POSE_ERROR * scale:
        warnings.append(f"camera pose error is {pose_error:.1f} px: "
                        "ball contacts and their places are doubtful")
    near, far = projector.court_to_image(np.array([[0.0, -5.0], [0.0, 5.0]]))
    if near[1] <= far[1]:
        warnings.append("the near half (y < 0) is not the lower one in the picture: "
                        "the court may be calibrated the wrong way round")
    return CalibrationCheck(len(used), len(hidden), len(ground), error, pose_error,
                            tuple(warnings))
