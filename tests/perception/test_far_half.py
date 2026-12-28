"""The closer look at the far half, on a synthetic wide camera."""

import numpy as np
import pytest

from padel_analysis.geometry.calibration import CalibrationPoint, calibration_from_points
from padel_analysis.geometry.lens import FISHEYE, Lens
from padel_analysis.perception.far_half import (
    CROP_HEIGHTS,
    CROP_WIDTH,
    LEAST_CONFIDENCE,
    SMALL,
    CloserLook,
    far_half,
    far_player_height,
    merged,
)
from padel_analysis.perception.ground_point import AnkleMidpoint
from padel_analysis.perception.pose_detector import PersonDetection

SIZE = (1920, 1080)
PLACES = [(x, y, 0.0) for x in (-5, 5) for y in (-3, 0, 6.95, 10)] + [
    (-5, 10, 3.0), (5, 10, 3.0), (-5, 0, 0.92), (5, 0, 0.92)]


def _camera(height, back, tilt, focal, lens):
    """A camera at the near end, `back` metres behind the net, and its projection."""
    a = np.deg2rad(tilt)
    rotation = np.array([[1, 0, 0], [0, -np.sin(a), -np.cos(a)], [0, np.cos(a), -np.sin(a)]])

    def project(point):
        ray = rotation @ (np.asarray(point, dtype=float) - [0.0, -back, height])
        ideal = ray[:2] / ray[2] * focal + [960.0, 540.0]
        return ideal if lens is None else lens.distort(ideal)[0]
    points = [CalibrationPoint(str(p), p[:2], tuple(project(p)), height=p[2]) for p in PLACES]
    return calibration_from_points(points, lens), project


@pytest.fixture
def wide():
    lens = Lens(FISHEYE, (800.0, 800.0), (960.0, 540.0), (-0.02, 0.003, 0.0, 0.0))
    return _camera(3.2, 10.2, 12.0, 800.0, lens)


@pytest.fixture
def broadcast():
    return _camera(8.0, 27.0, 15.0, 2700.0, None)


def _person(project, place, confidence=0.9, shift=(0.0, 0.0)):
    x, y = place
    feet, head = project((x, y, 0.0)) + shift, project((x, y, 1.75)) + shift
    half = (feet[1] - head[1]) / 6
    joints = np.zeros((17, 3))
    joints[:] = (*feet, 0.9)
    return PersonDetection(np.array([feet[0] - half, head[1], feet[0] + half, feet[1]]),
                           confidence, joints)


def test_far_players_are_small_for_a_wide_camera_only(wide, broadcast):
    assert far_player_height(wide[0], SIZE, 1600) < SMALL
    assert far_player_height(broadcast[0], SIZE, 1600) > SMALL


def test_the_part_holds_every_far_player_through_the_lens(wide):
    calibration, project = wide
    part = far_half(calibration, SIZE)
    for x in (-5.0, 0.0, 5.0):
        for y in (0.0, 5.0, 10.0):
            for z in (0.0, 2.2):
                u, v = project((x, y, z))
                assert part.left < u < part.right and part.top < v < part.bottom
    assert part.shape[0] in CROP_HEIGHTS and part.shape[1] == CROP_WIDTH
    # close to the proportions of its shape, so that little of it is padding
    ratio = (part.right - part.left) / (part.bottom - part.top)
    assert ratio == pytest.approx(part.shape[1] / part.shape[0], rel=0.02)
    assert part.cut(np.zeros((1080, 1920, 3))).shape[:2] == (
        part.bottom - part.top, part.right - part.left)


def test_only_people_standing_in_the_far_half_are_added(wide):
    calibration, project = wide
    part = far_half(calibration, SIZE)
    players = [_person(project, (-3.0, 4.0), 0.12), _person(project, (2.0, 9.5), 0.12)]
    behind_the_glass, beside = _person(project, (0.0, 12.0)), _person(project, (-6.5, 4.0))
    found = merged([], [*players, behind_the_glass, beside], part, calibration, AnkleMidpoint())
    assert found == players


def test_a_player_seen_twice_is_kept_once_from_the_closer_look(wide):
    calibration, project = wide
    part = far_half(calibration, SIZE)
    near, far = _person(project, (1.0, -4.0)), _person(project, (1.0, 3.0))
    again = _person(project, (1.0, 3.0), 0.6, shift=(1.5, -1.0))
    found = merged([near, far], [again], part, calibration, AnkleMidpoint())
    assert found[0] is near and found[1] is again and len(found) == 2


def test_two_players_side_by_side_both_stay(wide):
    calibration, project = wide
    part = far_half(calibration, SIZE)
    pair = [_person(project, (0.0, 5.0)), _person(project, (0.6, 6.0))]
    assert merged(pair[:1], pair, part, calibration, AnkleMidpoint()) == pair


def test_a_near_player_cut_by_the_edge_is_left_to_the_whole_picture(wide):
    calibration, project = wide
    part = far_half(calibration, SIZE)
    near = _person(project, (1.0, -3.0))
    # his top alone is in the part: without feet, he would seem to stand past the net
    top = PersonDetection(np.array([*near.bbox[:3], part.bottom - 1.0]), 0.8,
                          np.zeros((17, 3)))
    assert merged([near], [top], part, calibration, AnkleMidpoint()) == [near]


def test_the_closer_look_stands_in_for_a_detector(wide):
    calibration, project = wide
    part = far_half(calibration, SIZE)
    player = _person(project, (2.0, 8.0), 0.15)
    shift = np.array([part.left, part.top])

    class Detector:
        def prepare(self, frame, shape=None):
            return frame.shape[:2], shape

        def submit(self, prepared, min_confidence=0.25):
            if prepared == ((1080, 1920), None):
                assert min_confidence == 0.25
                return list
            assert prepared[1] == part.shape and min_confidence == LEAST_CONFIDENCE
            joints = player.keypoints.copy()
            joints[:, :2] -= shift
            return lambda: [PersonDetection(player.bbox - np.tile(shift, 2), 0.15, joints)]

    look = CloserLook(Detector(), part, calibration, AnkleMidpoint())
    [found] = look.submit(look.prepare(np.zeros((1080, 1920, 3), dtype=np.uint8)))()
    np.testing.assert_allclose(found.bbox, player.bbox)
    np.testing.assert_allclose(found.keypoints, player.keypoints)
