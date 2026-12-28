"""The whole command, with fakes in place of the three networks."""

import json
import signal

import cv2
import numpy as np
import pytest

from padel_analysis import match
from padel_analysis.ball.candidates import Candidate
from padel_analysis.pipeline import match_data

from .conftest import SCENE_FRAMES
from .schema import errors


class FakeDetector:
    def __init__(self, detections):
        self.detections, self.calls, self.fail_at = detections, 0, None

    def detect(self, frame):
        self.calls += 1
        if self.calls == self.fail_at:
            signal.raise_signal(signal.SIGTERM)
        return self.detections


class FakeFinder:
    """A ball crossing the picture, seen on every frame with its two neighbours."""

    def __call__(self, frames, index):
        if any(frames.get(f) is None for f in (index - 3, index, index + 3)):
            return []
        return [Candidate(700.0 + 12 * index, 500.0, 0.95)]


class FakeModel:
    """A strike or a bounce wherever the ball crosses given places."""

    def probabilities(self, features):
        probabilities = np.zeros((features.shape[0], 5))
        probabilities[:, 0] = 1.0
        # the second cue is the ball's x over the picture's width
        frames = np.round((features[:, 1] * 1920 - 700) / 12).astype(int)
        for index, frame in enumerate(frames):
            if features[index, 0] and frame in (6, 20):
                probabilities[index] = (0.05, 0.95, 0, 0, 0)
        return probabilities


@pytest.fixture
def command(tmp_path, scene, monkeypatch):
    """Return a function running the command on the synthetic scene: (code, events)."""
    video, _, detections = scene
    calibration = tmp_path / "court.json"
    ground = [(-5, 0), (5, 0), (-5, 6.95), (5, 6.95)]
    from padel_analysis.geometry.calibration import Calibration
    projector = Calibration.load(scene[1]).projector
    payload = json.loads(scene[1].read_text())
    for x, y in ground:
        u, v = projector.court_to_image(np.array([[x, y]]))[0]
        payload["points"].append({"name": f"{x},{y}", "court_xy": [x, y],
                                  "image_xy": [float(u), float(v)]})
    calibration.write_text(json.dumps(payload))
    for name in ("ball.pt", "contact.pt", "pose.pt"):
        (tmp_path / name).write_bytes(name.encode())
    detector = FakeDetector(detections)
    monkeypatch.setattr(match, "load_detectors", lambda *args: (detector, FakeFinder()))
    monkeypatch.setattr(match, "load_contact_model", lambda path: FakeModel())

    def run(capsys, *extra, out="out", video=video, calibration=calibration):
        code = match.main([
            "--video", str(video), "--calibration", str(calibration),
            "--out", str(tmp_path / out), "--weights", str(tmp_path / "ball.pt"),
            "--contact-weights", str(tmp_path / "contact.pt"),
            "--pose-weights", str(tmp_path / "pose.pt"), *extra])
        return code, [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    run.detector, run.folder, run.calibration = detector, tmp_path, calibration
    return run


def _output(command, out="out"):
    return json.loads((command.folder / out / "match_data.json").read_text())


def test_the_output_follows_the_contract(command, capsys):
    code, events = command(capsys)
    assert code == match.OK and events[-1]["event"] == "done"
    data = _output(command)
    assert errors(data) == []
    # the ball net has nothing to look ahead to on the last three frames
    assert data["quality"]["frames_analysed"] == SCENE_FRAMES - 3
    assert data["quality"]["four_players_share"] == 1.0
    assert data["video"]["frame_count"] == SCENE_FRAMES
    assert {t["slot"] for t in data["tracks"]} == {
        "near_left", "near_right", "far_left", "far_right"}
    left = next(t for t in data["tracks"] if t["slot"] == "near_left")
    assert left["xy"][0] == pytest.approx([-2.5, -6.0], abs=0.1)
    assert [c["frame"] for c in data["contacts"]] == [6, 20]
    assert data["contacts"][0]["confidence"] == 0.95
    assert len(data["engine"]["models"][0]["sha256"]) == 64
    assert data["engine"]["source_url"] == match.SOURCE_URL
    run = json.loads((command.folder / "out/run.json").read_text())
    assert {"decode", "players", "tracking", "ball", "contacts"} <= set(run["seconds"])


def test_a_real_frame_rate_sets_the_times(command, capsys, tmp_path):
    video = tmp_path / "slow.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (1920, 1080))
    for _ in range(SCENE_FRAMES):
        writer.write(np.zeros((1080, 1920, 3), dtype=np.uint8))
    writer.release()
    command(capsys, video=video)
    data = _output(command)
    assert data["video"]["fps"] == 25.0
    assert data["contacts"][1]["t"] == 20 / 25


@pytest.mark.parametrize("size", [4, 7, 100])
def test_where_the_slices_are_cut_changes_nothing(command, capsys, size, monkeypatch):
    monkeypatch.setattr(match_data, "WINDOW", 10)
    command(capsys, "--slice-frames", "30", out="whole")
    command(capsys, "--slice-frames", str(size), out="cut")
    assert _output(command, "whole") == _output(command, "cut")


@pytest.mark.parametrize("window", [5, 8, 21])
def test_contacts_are_found_once_whatever_the_window(command, capsys, window, monkeypatch):
    original = match_data.read_match
    monkeypatch.setattr(match_data, "read_match",
                        lambda *args: original(*args, window=window, context=12))
    command(capsys)
    assert [c["frame"] for c in _output(command)["contacts"]] == [6, 20]


def test_an_interrupted_run_resumes_to_the_same_result(command, capsys):
    command(capsys, "--slice-frames", "8", out="whole")
    command.detector.calls, command.detector.fail_at = 0, 19
    code, events = command(capsys, "--slice-frames", "8")
    assert code == match.INTERRUPTED and events[-1]["code"] == 130
    assert not (command.folder / "out/match_data.json").exists()

    command.detector.calls, command.detector.fail_at = 0, None
    code, events = command(capsys, "--slice-frames", "8")
    assert code == match.OK
    assert command.detector.calls == SCENE_FRAMES - 3 - 16
    assert next(e for e in events if e["event"] == "progress")["done"] == 16
    assert _output(command) == _output(command, "whole")


def test_slices_of_other_settings_are_refused_until_told(command, capsys):
    command(capsys)
    code, events = command(capsys, "--frames", "20")
    assert code == match.OTHER_RUN and "frames" in events[-1]["message"]
    (command.folder / "ball.pt").write_bytes(b"retrained")
    code, events = command(capsys)
    assert code == match.OTHER_RUN and "ball weights" in events[-1]["message"]
    assert _output(command)
    assert command(capsys, "--restart")[0] == match.OK


@pytest.mark.parametrize("extra, named", [
    (("--backend", "torch-half"), "backend"), (("--pose-every", "2"), "pose every"),
    (("--pose-size", "1280"), "pose size"), (("--far-players", "off"), "far half")])
def test_slices_of_two_ways_of_detecting_never_mix(command, capsys, extra, named):
    command(capsys)
    code, events = command(capsys, *extra)
    assert code == match.OTHER_RUN and named in events[-1]["message"]
    assert command(capsys, *extra, "--restart")[0] == match.OK
    assert command(capsys)[0] == match.OTHER_RUN


def test_the_version_of_tensorrt_is_part_of_the_settings(monkeypatch):
    from types import SimpleNamespace

    from padel_analysis.inference import tensorrt_engine

    args = match.parser().parse_args(
        ["--video", "v", "--calibration", "c", "--out", "o", "--backend", "tensorrt"])
    monkeypatch.setattr(tensorrt_engine, "tensorrt", lambda: SimpleNamespace(__version__="11.4"))
    assert match.detection_settings(args)["backend"] == "tensorrt 11.4"

    def missing():
        raise RuntimeError("TensorRT is not installed for this Python")
    monkeypatch.setattr(tensorrt_engine, "tensorrt", missing)
    with pytest.raises(match.Refused, match="not installed"):
        match.detection_settings(args)


@pytest.mark.parametrize("every", [2, 3])
def test_skipping_frames_does_not_depend_on_the_slices(command, capsys, every):
    command(capsys, "--pose-every", str(every), out="whole")
    command.detector.calls = 0
    command(capsys, "--pose-every", str(every), "--slice-frames", "7", "--start", "1",
            out="cut")
    whole, cut = _output(command, "whole"), _output(command, "cut")
    assert whole["contacts"] == cut["contacts"] and whole["quality"]["four_players_share"] == 1.0
    assert command.detector.calls < SCENE_FRAMES * 0.8


def test_new_contact_weights_reuse_the_detections(command, capsys):
    command(capsys)
    calls = command.detector.calls
    (command.folder / "contact.pt").write_bytes(b"retrained")
    assert command(capsys)[0] == match.OK
    assert command.detector.calls == calls


@pytest.mark.parametrize("extra", [
    ("--start", "30"), ("--start", "-1"), ("--frames", "0"), ("--slice-frames", "0"),
    ("--start", "28")])
def test_an_impossible_range_is_a_bad_input(command, capsys, extra):
    code, events = command(capsys, *extra)
    assert code == match.BAD_INPUT and events[-1]["event"] == "error"


def test_a_missing_or_unreadable_video_is_a_bad_input(command, capsys, tmp_path):
    assert command(capsys, video=tmp_path / "absent.mp4")[0] == match.BAD_INPUT
    (tmp_path / "text.mp4").write_text("not a video")
    assert command(capsys, video=tmp_path / "text.mp4")[0] == match.BAD_INPUT


def test_an_unusable_calibration_has_its_own_code(command, capsys, tmp_path):
    for content in ("{", "{}", "[]", '{"points": []}'):
        (tmp_path / "bad.json").write_text(content)
        code, _ = command(capsys, calibration=tmp_path / "bad.json")
        assert code == match.BAD_CALIBRATION


def test_too_few_visible_points_need_the_explicit_flag(command, capsys, scene):
    # the scene's own calibration has four ground points
    code, _ = command(capsys, calibration=scene[1])
    assert code == match.BAD_CALIBRATION
    code, events = command(capsys, "--allow-poor-calibration", calibration=scene[1])
    assert code == match.OK
    assert any("are needed" in w for w in _output(command)["calibration"]["warnings"])
    assert any(e["event"] == "warning" for e in events)


def test_an_unexpected_failure_is_reported_as_such(command, capsys, monkeypatch):
    def broken(*args):
        raise RuntimeError("no memory left")
    monkeypatch.setattr(match, "load_detectors", broken)
    code, events = command(capsys)
    assert code == match.FAILED and "no memory left" in events[-1]["message"]
