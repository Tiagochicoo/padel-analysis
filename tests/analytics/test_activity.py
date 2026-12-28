import pytest

from padel_analysis.analytics.activity import ActivityRules, activity_rallies, moving_times

FPS = 25.0


def _strikes(*times):
    return [(t, "raquette") for t in times]


def _moving(start, end):
    return [i / FPS for i in range(round(start * FPS), round(end * FPS))]


def test_no_contact_gives_no_rally_however_much_the_ball_moves():
    assert activity_rallies([], _moving(0, 60), FPS) == []


def test_a_long_silence_separates_two_rallies():
    contacts = _strikes(1.0, 2.0, 3.0, 20.0, 21.5)
    found = activity_rallies(contacts, [], FPS)
    assert [(r.start, r.end, r.contacts) for r in found] == [
        (1.0, 3.0, (0, 1, 2)), (20.0, 21.5, (3, 4))]


def test_a_missed_contact_is_bridged_only_while_the_ball_is_seen_moving():
    contacts = _strikes(1.0, 2.0, 6.0, 7.0)
    assert len(activity_rallies(contacts, [], FPS)) == 2
    assert len(activity_rallies(contacts, _moving(2.0, 6.0), FPS)) == 1
    assert len(activity_rallies(contacts, _moving(2.0, 3.0), FPS)) == 2


def test_a_moving_ball_never_bridges_the_time_between_two_points():
    contacts = _strikes(1.0, 2.0, 12.0, 13.0)
    assert len(activity_rallies(contacts, _moving(0, 20), FPS)) == 2


def test_a_ball_rolling_without_being_struck_is_not_a_rally():
    assert activity_rallies([(t, "sol") for t in (1.0, 2.0, 3.0)], [], FPS) == []
    assert activity_rallies([(1.0, "raquette"), (2.0, "sol"), (3.0, "sol")], [], FPS) == []


def test_two_contacts_at_once_are_too_short_for_a_rally():
    assert activity_rallies(_strikes(1.0, 1.2), [], FPS) == []


def test_indices_refer_to_the_contacts_as_given():
    found = activity_rallies(_strikes(3.0, 1.0, 2.0), [], FPS)
    assert found[0].contacts == (1, 2, 0)


def test_the_silence_is_inclusive_and_adjustable():
    contacts = _strikes(0.0, 2.5)
    assert len(activity_rallies(contacts, [], FPS)) == 1
    assert activity_rallies(contacts, [], FPS, ActivityRules(silence=2.0)) == []


@pytest.mark.parametrize("fps", [25.0, 30.0, 60.0])
def test_the_ball_speed_does_not_depend_on_the_frame_rate(fps):
    # one picture height in two seconds, then still; the threshold is 0.15 per second
    count = round(2 * fps)
    ball = [(100.0, 1000.0 * i / count) for i in range(count)] + [(100.0, 1000.0)] * count
    times = moving_times(ball, fps, 1000.0)
    assert min(times) == pytest.approx(0.1, abs=0.05)
    assert max(times) == pytest.approx(2.0, abs=0.1)
    assert len(times) == pytest.approx(1.9 * fps, abs=0.12 * fps)


def test_an_unseen_ball_is_not_moving():
    assert moving_times([None, (0.0, 0.0), None, (500.0, 0.0), None] * 3, 10.0, 100.0) == []
