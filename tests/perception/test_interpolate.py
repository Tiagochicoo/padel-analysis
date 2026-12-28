import numpy as np
import pytest

from padel_analysis.perception.interpolate import between, overlaps
from padel_analysis.perception.pose_detector import PersonDetection


def _person(x, confidence=0.9, joint=0.8):
    joints = np.full((17, 3), joint)
    joints[:, 0], joints[:, 1] = x + 10.0, 50.0
    return PersonDetection(np.array([x, 0.0, x + 40.0, 100.0]), confidence, joints)


def test_a_player_is_placed_in_proportion_of_the_time_gone_by():
    [found] = between([_person(100.0)], [_person(109.0, 0.7, 0.4)], 1 / 3)
    assert found.bbox == pytest.approx([103.0, 0.0, 143.0, 100.0])
    assert found.keypoints[0] == pytest.approx([113.0, 50.0, 0.4])
    assert found.confidence == 0.7


def test_people_are_matched_whatever_their_order():
    found = between([_person(0.0), _person(500.0)], [_person(510.0), _person(6.0)], 0.5)
    assert sorted(p.bbox[0] for p in found) == [3.0, 505.0]


def test_two_people_far_apart_are_never_mixed():
    # as after a cut: the nearer frame decides
    assert [p.bbox[0] for p in between([_person(0.0)], [_person(900.0)], 0.5)] == [0.0]
    assert [p.bbox[0] for p in between([_person(0.0)], [_person(900.0)], 2 / 3)] == [900.0]


def test_an_empty_frame_on_either_side():
    assert between([], [], 0.5) == []
    assert len(between([_person(0.0)], [], 0.5)) == 1
    assert between([], [_person(0.0)], 0.5) == []


def test_overlap_of_boxes():
    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0], [50.0, 0.0, 60.0, 10.0]])
    assert overlaps(boxes[:1], boxes)[0] == pytest.approx([1.0, 1 / 3, 0.0])
