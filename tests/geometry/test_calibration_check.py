import dataclasses

import numpy as np
import pytest

from padel_analysis.geometry.calibration import CalibrationPoint
from padel_analysis.geometry.calibration_check import check_calibration

SIZE = (1920, 1080)
GROUND = [(-5, 10), (5, 10), (-5, 6.95), (5, 6.95), (-5, 0), (5, 0), (-5, -6.95), (5, -6.95)]
CONTROL = [(0, 0), (0, 6.95)]


@pytest.fixture
def points(synthetic_pose):
    """A flawless calibration: eight ground points, two walls tops, two controls."""
    pose, _, _ = synthetic_pose

    def point(x, y, height=0.0, control=False):
        u, v = pose.project([[x, y, height]])[0]
        return CalibrationPoint(f"{x},{y},{height}", (x, y), (float(u), float(v)), control, height)

    return [*(point(x, y) for x, y in GROUND), point(-5, 10, 3.0), point(5, 10, 3.0),
            *(point(x, y, control=True) for x, y in CONTROL)]


def _moved(point, dx=0.0, dy=0.0):
    x, y = point.image_xy
    return dataclasses.replace(point, image_xy=(x + dx, y + dy))


def test_a_flawless_calibration_gives_no_warning(points):
    check = check_calibration(points, SIZE)
    assert check.warnings == () and check.enough_points
    assert (check.points_used, check.points_off_screen, check.visible_ground) == (10, 0, 8)
    assert check.ground_error_px == pytest.approx(0.0, abs=0.01)
    assert check.pose_error_px < 2.0


def test_points_outside_the_picture_are_counted_and_named(points):
    check = check_calibration(points, (1920, 700))
    outside = [p for p in points if not p.is_control and p.image_xy[1] >= 700]
    assert outside and check.points_off_screen == len(outside)
    assert outside[0].name in check.warnings[0]


def test_too_few_visible_ground_points_are_not_enough(points):
    kept = points[:5] + points[8:]
    check = check_calibration(kept, SIZE)
    assert check.visible_ground == 5 and not check.enough_points


def test_a_misplaced_control_point_raises_the_error(points):
    moved = [*points[:-1], _moved(points[-1], dx=30.0)]
    check = check_calibration(moved, SIZE)
    assert check.ground_error_px == pytest.approx(30.0 / np.sqrt(2), abs=0.5)
    assert any("ground reprojection" in w for w in check.warnings)


def test_a_wall_point_that_does_not_fit_the_camera_is_reported(points):
    moved = [*points[:8], _moved(points[8], dy=150.0), *points[9:]]
    check = check_calibration(moved, SIZE)
    assert check.ground_error_px < 0.01
    assert any("camera pose" in w for w in check.warnings)


def test_without_control_the_error_is_said_to_be_that_of_the_fit(points):
    check = check_calibration(points[:10], SIZE)
    assert check.ground_error_px is not None
    assert any("not independent" in w for w in check.warnings)


def test_an_exact_fit_has_no_measurable_error(points):
    check = check_calibration([*points[:3], points[4], *points[8:10]], SIZE)
    assert check.ground_error_px is None


def test_a_court_calibrated_backwards_is_reported(points):
    turned = [dataclasses.replace(p, court_xy=(-p.court_xy[0], -p.court_xy[1])) for p in points]
    assert any("wrong way round" in w for w in check_calibration(turned, SIZE).warnings)


def test_a_calibration_without_raised_points_is_refused(points):
    with pytest.raises(ValueError, match="above the ground"):
        check_calibration(points[:8], SIZE)


def test_points_that_are_not_numbers_are_refused(points):
    with pytest.raises(ValueError, match="finite"):
        check_calibration([_moved(points[0], dx=float("nan")), *points[1:]], SIZE)
