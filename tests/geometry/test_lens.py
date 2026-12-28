"""Lens distortion, on points distorted by formulas written out here."""

import json

import numpy as np
import pytest

from padel_analysis.geometry.calibration import (
    Calibration,
    CalibrationPoint,
    calibration_from_points,
)
from padel_analysis.geometry.calibration_check import check_calibration
from padel_analysis.geometry.camera import CameraPose, pose_from_calibration
from padel_analysis.geometry.lens import BROWN, FISHEYE, Lens

SIZE = (1920, 1080)
WIDE = Lens(BROWN, (1400.0, 1390.0), (950.0, 545.0), (-0.28, 0.07, 0.001, -0.0015), SIZE)
FISH = Lens(FISHEYE, (900.0, 905.0), (965.0, 535.0), (-0.03, 0.006, -0.002, 0.0004), SIZE)
LENSES = pytest.mark.parametrize("lens", [WIDE, FISH], ids=["brown", "fisheye"])
GROUND = [(-5, -6.95), (5, -6.95), (-5, 0), (5, 0), (-5, 6.95), (5, 6.95), (-5, 10), (5, 10)]
RAISED = [(-5, 10, 4.0), (5, 10, 4.0), (-5, 0, 0.92), (5, 0, 0.92)]


def _filmed(lens, camera_points):
    """The textbook models, without OpenCV."""
    x, y = (camera_points[:, :2] / camera_points[:, 2:]).T
    r2 = x * x + y * y
    a, b, c, d = lens.coefficients
    if lens.model == BROWN:
        radial = 1 + a * r2 + b * r2 * r2
        u = x * radial + 2 * c * x * y + d * (r2 + 2 * x * x)
        v = y * radial + c * (r2 + 2 * y * y) + 2 * d * x * y
    else:
        r = np.sqrt(r2)
        angle = np.arctan(r)
        bent = angle * (1 + a * angle**2 + b * angle**4 + c * angle**6 + d * angle**8)
        ratio = np.divide(bent, r, out=np.ones_like(r), where=r > 1e-12)
        u, v = x * ratio, y * ratio
    return np.column_stack([u * lens.focal[0] + lens.centre[0],
                            v * lens.focal[1] + lens.centre[1]])


def _seen(lens, pose, points):
    points = np.asarray(points, dtype=np.float64)
    if points.shape[1] == 2:
        points = np.column_stack([points, np.zeros(len(points))])
    return _filmed(lens, points @ pose.rotation.T + pose.translation)


def _calibration(lens, pose, with_lens=True):
    places = [(x, y, 0.0) for x, y in GROUND] + RAISED
    pixels = _seen(lens, pose, places)
    return calibration_from_points([
        CalibrationPoint(f"p{i}", (x, y), (float(u), float(v)), height=z)
        for i, ((x, y, z), (u, v)) in enumerate(zip(places, pixels, strict=True))
    ], lens if with_lens else None)


@LENSES
def test_distorting_follows_the_published_model_and_is_undone(lens):
    xs, ys = np.meshgrid(np.linspace(0, 1920, 9), np.linspace(0, 1080, 7))
    grid = np.column_stack([xs.ravel(), ys.ravel()])
    ideal = lens.undistort(grid)
    rays = np.column_stack([(ideal - lens.centre) / lens.focal, np.ones(len(ideal))])
    np.testing.assert_allclose(_filmed(lens, rays), grid, atol=1e-3)
    np.testing.assert_allclose(lens.distort(ideal), grid, atol=1e-3)
    assert np.abs(ideal - grid).max() > 50


@LENSES
def test_the_ground_is_placed_right_only_with_the_lens(lens, synthetic_pose):
    pose = synthetic_pose[0]
    places = np.array([(-4.0, -6.0), (3.5, -3.0), (0.0, 5.0), (4.5, 8.0)])
    pixels = _seen(lens, pose, places)
    known = _calibration(lens, pose).projector
    np.testing.assert_allclose(known.image_to_court(pixels), places, atol=1e-3)
    np.testing.assert_allclose(known.court_to_image(places), pixels, atol=0.02)
    ignored = _calibration(lens, pose, with_lens=False).projector
    assert np.abs(ignored.image_to_court(pixels) - places).max() > 0.05


@LENSES
def test_the_camera_pose_projects_and_casts_rays_through_the_lens(lens, synthetic_pose):
    truth = synthetic_pose[0]
    found = pose_from_calibration(_calibration(lens, truth), SIZE)
    np.testing.assert_allclose(found.camera_centre, truth.camera_centre, atol=0.01)
    place = np.array([2.0, 7.0, 2.5])
    pixel = _seen(lens, truth, [place])[0]
    np.testing.assert_allclose(found.project([place])[0], pixel, atol=0.05)
    origin, direction = found.ray(tuple(pixel))
    distance = np.linalg.norm(np.cross(place - origin, direction))
    assert distance < 0.01


@LENSES
def test_the_ground_and_the_pose_agree_on_the_same_pixel(lens, synthetic_pose):
    calibration = _calibration(lens, synthetic_pose[0])
    pixel = _seen(lens, synthetic_pose[0], [(-3.0, 4.0)])[0]
    origin, direction = pose_from_calibration(calibration, SIZE).ray(tuple(pixel))
    on_floor = origin - direction * origin[2] / direction[2]
    np.testing.assert_allclose(on_floor[:2], calibration.projector.image_to_court(pixel)[0],
                               atol=0.01)


@LENSES
def test_the_lens_survives_a_save_and_a_load(lens, synthetic_pose, tmp_path):
    calibration = _calibration(lens, synthetic_pose[0])
    calibration.save(tmp_path / "court.json")
    loaded = Calibration.load(tmp_path / "court.json")
    assert loaded.lens == lens
    check = check_calibration(loaded, SIZE)
    assert check.ground_error_px < 0.05 and check.pose_error_px < 0.05


def test_without_a_lens_nothing_changes(synthetic_pose, tmp_path):
    """The numbers of an old file come out of the same operations, to the last bit."""
    calibration = _calibration(WIDE, synthetic_pose[0], with_lens=False)
    calibration.save(tmp_path / "court.json")
    assert set(json.loads((tmp_path / "court.json").read_text())) == {"points"}
    loaded = Calibration.load(tmp_path / "court.json")
    assert loaded.lens is None
    whole, bare = pose_from_calibration(loaded, SIZE), pose_from_calibration(loaded.points, SIZE)
    assert np.array_equal(whole.rotation, bare.rotation)
    assert np.array_equal(whole.intrinsics, bare.intrinsics)
    assert whole.lens is None


def test_a_null_distortion_is_a_perfect_lens(synthetic_pose):
    pose, objects, pixels = synthetic_pose
    lens = Lens(BROWN, (1400.0, 1400.0), (960.0, 540.0), (0.0, 0.0, 0.0, 0.0))
    found = CameraPose.from_correspondences(objects, pixels, lens.intrinsics, lens)
    np.testing.assert_allclose(found.project(objects), pose.project(objects), atol=1e-3)


@pytest.mark.parametrize("payload", [
    {"model": "sphere", "focal": [1, 1], "centre": [0, 0]},
    {"focal": [1000, 1000], "centre": [960, 540], "k3": 0.1},
    {"model": "fisheye", "focal": [1000, 1000], "centre": [960, 540], "p1": 0.1},
    {"focal": [0, 1000], "centre": [960, 540]},
    {"focal": [1000], "centre": [960, 540]},
    {"focal": [1000, 1000], "centre": [960, 540], "k1": float("nan")},
])
def test_an_impossible_lens_is_refused(payload):
    with pytest.raises(ValueError):
        Lens.from_json(payload)


def test_a_lens_that_does_not_fit_the_video_is_refused(synthetic_pose):
    calibration = _calibration(WIDE, synthetic_pose[0])
    with pytest.raises(ValueError, match="measured at 1920x1080"):
        check_calibration(calibration, (1280, 720))
    folding = Lens(BROWN, (700.0, 700.0), (960.0, 540.0), (-0.6, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="cannot be undone"):
        folding.check(SIZE)
