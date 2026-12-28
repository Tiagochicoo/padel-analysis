import pytest

from padel_analysis.pipeline.match_data import (
    FoundContact,
    MatchResult,
    _already_found,
    describe,
    slot_names,
)


def _contact(frame, kind="raquette", point=None, confidence=0.9):
    return FoundContact(frame, kind, (100.0, 100.0), None, point, confidence)


def _track(x, y, frames=300):
    return {f: (x, y) for f in range(frames)}


def _result(contacts=(), ball=None, positions=None, frames=300):
    return MatchResult(
        frames=list(range(frames)), positions=positions or {}, contacts=list(contacts),
        ball={f: (0.0, 0.0) for f in range(frames)} if ball is None else ball,
        strikes={c.frame: {"people": [], "assignment": {}} for c in contacts})


def test_left_is_the_smaller_x_in_both_halves():
    names = slot_names({"near_1": _track(3, -5), "near_2": _track(-3, -5),
                        "far_1": _track(-1, 5), "far_2": _track(-2, 5)})
    assert names == {"near_2": "near_left", "near_1": "near_right",
                     "far_2": "far_left", "far_1": "far_right"}


def test_a_lone_player_is_named_from_their_own_side():
    assert slot_names({"far_1": _track(2, 5)}) == {"far_1": "far_right"}


def test_an_empty_result_says_unknown_rather_than_zero():
    measured = describe(MatchResult(), 25.0, 1080)
    assert measured["quality"] == {"frames_analysed": 0, "four_players_share": None,
                                   "ball_visible_share": None}
    assert measured["tracks"] == measured["contacts"] == measured["rallies"] == []


def test_times_follow_the_real_frame_rate():
    measured = describe(_result([_contact(50), _contact(100)],
                                positions={"near_1": _track(1, -5)}), 25.0, 1080)
    assert [c["t"] for c in measured["contacts"]] == [2.0, 4.0]
    assert measured["tracks"][0]["t"][25] == 1.0
    assert (measured["rallies"][0]["start_s"], measured["rallies"][0]["end_s"]) == (2.0, 4.0)
    assert measured["rallies"][0]["confidence"] is None


def test_four_players_are_counted_on_the_frames_that_have_them_all():
    positions = {"near_1": _track(1, -5), "near_2": _track(-1, -5), "far_1": _track(1, 5),
                 "far_2": _track(-1, 5, frames=75)}
    assert describe(_result(positions=positions), 30.0, 1080)["quality"][
        "four_players_share"] == 0.25


def _volleys(contacts, **others):
    found = describe(_result(contacts, **others), 30.0, 1080)["contacts"]
    return [c["is_volley"] for c in found if c["surface"] == "racket"]


def test_a_volley_is_a_stroke_with_no_bounce_since_the_last_one():
    floor = _contact(65, "sol", (0.0, 5.0, 0.0))
    assert _volleys([_contact(30), floor, _contact(90), _contact(130)]) == [None, False, True]


def test_a_volley_is_not_claimed_when_the_ball_was_out_of_sight():
    ball = {f: (0.0, 0.0) for f in range(300) if not 40 <= f < 60}
    assert _volleys([_contact(30), _contact(70)], ball=ball) == [None, None]


def test_a_wall_without_a_bounce_betrays_a_missed_bounce():
    wall = _contact(50, "verre", (0.0, 10.0, 1.0))
    assert _volleys([_contact(30), wall, _contact(70)]) == [None, None]


def test_a_stroke_outside_any_rally_is_not_told_volley_or_not():
    assert _volleys([_contact(30)]) == [None]


def test_a_bounce_far_outside_the_cage_has_no_place():
    points = [(0.0, 5.0, 0.0), (0.0, 25.0, 0.0), None]
    contacts = [_contact(30 * (i + 1), "sol", p, None) for i, p in enumerate(points)]
    measured = describe(_result(contacts), 30.0, 1080)["contacts"]
    assert [c["court_xy"] for c in measured] == [[0.0, 5.0], None, None]
    assert [c["slot"] for c in measured] == [None] * 3


@pytest.mark.parametrize(("frame", "kind", "known"), [
    (102, "raquette", True), (105, "raquette", False), (102, "sol", False)])
def test_a_contact_seen_by_two_windows_is_kept_once(frame, kind, known):
    assert _already_found([_contact(99)], _contact(frame, kind), border=100) is known


def test_a_contact_of_the_same_window_is_not_a_repeat():
    assert not _already_found([_contact(101)], _contact(103), border=100)
