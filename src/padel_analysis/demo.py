"""Demonstration video: players, minimap, ball, and the court zone each contact lit.

Two passes: the ball is chosen over the whole sequence at once, so the first pass
analyses every frame and saves what the drawing needs, and the second draws. `--reuse`
skips the first. What is shown is filtered for display only; the figures of the
evaluation report are computed without that filter.

Usage:
    python -m padel_analysis.demo --video <video.mp4> \
        --calibration ground_truth/calibrations/<name>.json \
        --weights weights/ball_net.pt --start 16000 --frames 1800 --out outputs/demo.mp4
"""

import argparse
import pickle
from pathlib import Path

import numpy as np

from .ball.candidates import demote_inside_boxes
from .ball.confidence import confident_path, path_scores
from .ball.contacts import find_contacts
from .ball.path import best_path
from .ball.smoothing import despike, smooth_path
from .contact.gesture import gesture_near, strikes
from .contact.surfaces import Verdict, classify
from .geometry.calibration import Calibration
from .geometry.camera import court_surfaces, pose_from_calibration
from .geometry.court import Court
from .io.prefetch import prefetched
from .io.stage_timer import StageTimer
from .io.video_source import VideoSource
from .perception.appearance import torso_histogram
from .perception.ground_point import AnkleMidpoint
from .perception.interpolate import between
from .perception.pose_detector import PoseDetector
from .rallies import strikers
from .render.ball_overlay import (
    ContactEvent,
    contact_label,
    draw_ball,
    draw_hitter,
    following_box,
    hitter_box,
    trail,
    visible_events,
)
from .render.court_zones import draw_zone, impact_patch, zone_of
from .render.minimap import Minimap
from .render.overlay import draw_people, paste_minimap
from .render.video_writer import VideoWriter
from .tracking.court_constraint import CourtObservation, CourtSlotTracker

SPACING = 3
READ_AHEAD = 4
"""Frames decoded in advance, then resized in advance: some 20 MB for each at 1080 lines."""
GESTURE_SPEED = 8.0
STRIKE_SPEED = 20.0
CONTACT_SPAN = 3
CONTACT_SHARPNESS = 0.40
CONTACT_REACH = 2
LEFT_WRIST, RIGHT_WRIST = 9, 10


class _AtOnce:
    """A detector or a ball finder that only knows how to answer immediately."""

    def __init__(self, answer) -> None:
        self._answer = answer

    def prepare(self, frame):
        return frame

    def submit(self, *prepared):
        answer = self._answer(*prepared)
        return lambda: answer


def analyse(
    args: argparse.Namespace, detector=None, finder=None, stages: StageTimer | None = None,
    progress=None, keep_observations: bool = False, pose_every: int = 1,
) -> dict:
    """Run the first pass: what the drawing needs, frame by frame, then the ball path.

    Frames are read in one thread and resized in another, and each frame's networks run
    while the answers for the frame before are read.

    Args:
        detector, finder: the player detector and the ball net, when already loaded.
        stages: where the time spent per stage is added up, waiting included.
        progress: called with the number of frames done after each one, instead of
            printing every 300.
        keep_observations: also keep each person's court position and torso colours, so
            the players can be tracked again without reading the video.
        pose_every: look for people on the frames whose number is a multiple of this only,
            and interpolate between them; at most the ball net's look-ahead.
    """
    if not 1 <= pose_every <= SPACING:
        raise ValueError(f"pose_every must be between 1 and {SPACING}")
    if finder is None:
        from .ball.heatmap_net import NetCandidates

        finder = NetCandidates(args.weights, spacing=SPACING)
    detector = PoseDetector() if detector is None else detector
    if not hasattr(detector, "submit"):
        detector = _AtOnce(detector.detect)
    if not hasattr(finder, "submit"):
        finder = _AtOnce(finder)
    stages = StageTimer() if stages is None else stages
    calibration = Calibration.load(args.calibration)
    tracker = CourtSlotTracker()
    strategy = AnkleMidpoint()
    start, stop = args.start, args.start + args.frames - 1
    frames: dict[int, dict] = {}
    pictures: dict[int, np.ndarray] = {}
    for_pose: dict[int, object] = {}
    for_ball: dict[int, object] = {}
    people = _People(detector, for_pose, pose_every)

    def prepared(decoded):
        for index, frame in decoded:
            yield (index, frame, detector.prepare(frame) if index % pose_every == 0 else None,
                   finder.prepare(frame))

    def finish(middle: int, ball) -> None:
        with stages.measure("players"):
            detections = people.at(middle)
        with stages.measure("tracking"):
            observations = observe(detections, pictures[middle], calibration, strategy)
            assignment = tracker.update(observations)
        with stages.measure("ball"):
            raw = ball()
        frames[middle] = {
            "people": detections,
            "assignment": assignment,
            "positions": {
                name: (
                    float(observations[i].court_xy[0]),
                    float(observations[i].court_xy[1]),
                )
                for name, i in assignment.items()
            },
            "wrists": [
                (float(k[0]), float(k[1]))
                for d in detections
                for k in (d.keypoints[LEFT_WRIST], d.keypoints[RIGHT_WRIST])
                if k[2] > 0.3
            ],
            "raw": raw,
            "candidates": demote_inside_boxes(raw, [d.bbox for d in detections]),
        }
        if keep_observations:
            frames[middle]["observations"] = observations
        if progress is not None:
            progress(middle - start + 1)
        elif (middle - start + 1) % 300 == 0:
            print(f"  {middle - start + 1}/{args.frames}", flush=True)

    with VideoSource(args.video) as source:
        size = (source.metadata.width, source.metadata.height)
        waiting = None
        reading = source.iter_frames(start=max(0, start - SPACING), stop=stop + SPACING + 1)
        with (prefetched(reading, READ_AHEAD) as decoded,
              prefetched(prepared(decoded), READ_AHEAD) as items):
            for index, frame, pose_input, ball_input in stages.over("decode", items):
                pictures[index], for_ball[index] = frame, ball_input
                if pose_input is not None:
                    for_pose[index] = pose_input
                for held in (pictures, for_pose, for_ball):
                    for old in [f for f in held if f < index - 2 * SPACING]:
                        del held[old]
                middle = index - SPACING
                if not start <= middle <= stop:
                    continue
                with stages.measure("players"):
                    people.submit(middle)
                with stages.measure("ball"):
                    ball = finder.submit(for_ball, middle)
                if waiting is not None:
                    finish(*waiting)
                waiting = middle, ball
            if waiting is not None:
                finish(*waiting)

    with stages.measure("ball_path"):
        path = best_path({f: v["candidates"] for f, v in frames.items()}, start, stop)
    return {"start": start, "stop": stop, "size": size, "frames": frames, "path": path}


class _People:
    """The people of each frame, detected on some and interpolated on the others.

    Which frames are analysed depends on their number alone, never on where a slice starts.
    """

    def __init__(self, detector, prepared: dict, every: int) -> None:
        self._detector, self._prepared, self._every = detector, prepared, every
        self._pending: dict[int, object] = {}
        self._found: dict[int, list] = {}

    def _around(self, frame: int) -> tuple[int, int]:
        before = frame - frame % self._every
        return before, before if before == frame else before + self._every

    def submit(self, frame: int) -> None:
        """Queue what this frame needs and was not queued yet."""
        for key in self._around(frame):
            if key not in self._pending and key not in self._found:
                self._pending[key] = self._detector.submit(self._prepared[key])

    def at(self, frame: int) -> list:
        before, after = self._around(frame)
        for key in (before, after):
            if key not in self._found:
                self._found[key] = self._pending.pop(key)()
        for old in [f for f in self._found if f < before]:
            del self._found[old]
        if before == after:
            return self._found[before]
        return between(self._found[before], self._found[after], (frame - before) / self._every)


def observe(detections, image, calibration, strategy) -> list[CourtObservation]:
    """Return each detected person placed on the court, with the colours of their torso."""
    observations = []
    for detection in detections:
        point, confidence = strategy(detection)
        court_xy = calibration.projector.image_to_court(point.reshape(1, 2))[0]
        observations.append(CourtObservation(
            court_xy=court_xy,
            confidence=confidence,
            appearance=torso_histogram(image, detection.bbox),
        ))
    return observations


def retrack(analysis: dict, video: Path, calibration: Calibration) -> dict:
    """Return the same analysis with the players' identities tracked again.

    Detections are kept; the video is read again only for the torso colours. The saved
    analysis is left untouched.
    """
    tracker = CourtSlotTracker()
    strategy = AnkleMidpoint()
    frames = {}
    with VideoSource(video) as source:
        for index, image in source.iter_frames(start=analysis["start"],
                                                stop=analysis["stop"] + 1):
            data = analysis["frames"][index]
            observations = observe(data["people"], image, calibration, strategy)
            assignment = tracker.update(observations)
            frames[index] = {
                **data,
                "assignment": assignment,
                "positions": {
                    name: (float(observations[i].court_xy[0]), float(observations[i].court_xy[1]))
                    for name, i in assignment.items()
                },
            }
    return {**analysis, "frames": frames}


def build_events(
    analysis: dict, calibration, threshold: float = 0.7, min_run: int = 8
) -> tuple[dict, dict, list[ContactEvent], object]:
    """Return the displayed ball path and the contacts shown on it, from a saved analysis.

    Kept apart from the drawing so the measurement scripts score what the video shows.
    `calibration` is a `Calibration`, or its points alone for a lens without distortion.
    """
    court = Court()
    frames = analysis["frames"]
    raw = {f: v["raw"] for f, v in frames.items()}
    # the display path reads the network scores as they are, so it can give up
    # where the ball is not
    path = best_path(
        raw, analysis["start"], analysis["stop"], weight=960.0, absent_cost=150.0,
        absolute=True,
    )
    scores = path_scores(path, raw)
    # for display only: confidence, then removal of isolated outliers
    shown = despike(confident_path(path, scores, threshold, min_run))

    pose = pose_from_calibration(calibration, analysis["size"])
    surfaces = court_surfaces(court)
    events: list[ContactEvent] = []
    # contacts are searched on a smoothed trajectory: every zigzag of the raw path
    # would pass for a turn
    players = {f: (v["people"], v["assignment"]) for f, v in frames.items()}
    turns = find_contacts(
        smooth_path(shown, cuts=[], process_noise=100.0), span=CONTACT_SPAN,
        sharpness=CONTACT_SHARPNESS,
    )
    for contact in turns:
        ball = shown.get(contact.frame)
        if ball is None:
            continue
        # a close wrist without a gesture is not a stroke: the racket is ruled out and
        # the surface is decided by geometry alone
        gesture = max(
            gesture_near(players, f, shown.get(f)) for f in range(contact.frame - 3, contact.frame + 4)
        )
        wrists = frames[contact.frame]["wrists"] if gesture >= GESTURE_SPEED else []
        verdict = classify(ball, wrists, pose, surfaces)
        label = contact_label(verdict)
        if label is None:
            continue
        # a ray that meets only one surface points outside the play; a display filter
        if label != "RAQUETTE" and verdict.candidates == 1:
            continue
        box = hitter_box(ball, frames[contact.frame]["people"]) if label == "RAQUETTE" else None
        events.append(
            ContactEvent(contact.frame, label, ball, zone_of(verdict, court), box)
        )
    # strokes along the camera axis barely bend the trajectory: they are read from
    # the striker's gesture, which must be clearer without a turn than with one
    found = [e.frame for e in events]
    for frame in strikes(players, shown, analysis["start"], analysis["stop"], STRIKE_SPEED,
                         taken=found):
        ball = shown[frame]
        events.append(ContactEvent(frame, "RAQUETTE", ball, None,
                                   hitter_box(ball, frames[frame]["people"])))
    events.sort(key=lambda e: e.frame)
    return path, shown, events, pose


LABEL_OF_ANSWER = {"raquette": "RAQUETTE", "sol": "SOL", "verre": "VITRE",
                   "grillage": "GRILLAGE", "filet": "FILET"}


def learned_events(
    analysis: dict, calibration, model, threshold: float = 0.7,
    whole_zone: bool = True, infer_walls: bool = True,
) -> tuple[dict, dict, list[ContactEvent], object]:
    """Return the same as `build_events`, with the contacts decided by a trained model.

    The rule chain still runs: its decisions are one of the cues the model reads.
    """
    from .contact.learned import decode, frame_features

    path, shown, rule_events, pose = build_events(analysis, calibration)
    court = Court()
    surfaces = court_surfaces(court)
    features, material = frame_features(analysis, path, shown, rule_events, pose, surfaces)
    probabilities = model.probabilities(features)
    answers = decode(probabilities, material, analysis["start"], threshold)
    if infer_walls:
        answers = with_inferred_walls(answers, probabilities, material, analysis, shown, path,
                                      pose, surfaces)

    frames = analysis["frames"]
    events: list[ContactEvent] = []
    for frame, answer in answers.items():
        ball = ball_near(frame, shown, path, CONTACT_REACH)
        if ball is None:
            continue
        label = LABEL_OF_ANSWER[answer]
        if label == "RAQUETTE":
            if frame not in frames:
                continue
            box = hitter_box(ball, frames[frame]["people"])
            events.append(ContactEvent(frame, label, ball, None, box))
            continue
        verdict = _verdict_on(label, ball, pose, surfaces)
        light = zone_of if whole_zone else impact_patch
        zone = light(verdict, court) if verdict is not None else None
        point = verdict.point if verdict is not None else None
        events.append(ContactEvent(frame, label, ball, zone, point=point))
    return path, shown, events, pose


def with_inferred_walls(answers: dict[int, str], probabilities: np.ndarray, material: np.ndarray,
                        analysis: dict, shown: dict, path: dict, pose, surfaces) -> dict[int, str]:
    """Return the model's contacts, with the walls that the pace of the ball implies.

    Each bounce is placed on the floor by the ray through the ball, each strike at the
    striker's feet.
    """
    from .contact.glass_inference import Touch, inferred_walls
    from .contact.learned import CLASS_OF_ANSWER, MESH_WALL

    start, frames = analysis["start"], analysis["frames"]
    balls = {frame: ball_near(frame, shown, path, CONTACT_REACH) for frame in answers}
    players = strikers(frames, [(frame, hitter_box(balls[frame], frames[frame]["people"]),
                                 balls[frame])
                                for frame, answer in answers.items()
                                if answer == "raquette" and balls[frame] is not None and frame in frames])
    touches = []
    for frame, answer in sorted(answers.items()):
        ball = balls[frame]
        side = place = None
        if ball is not None and answer == "sol":
            meeting = surfaces[0].intersect(*pose.ray(ball))
            if meeting is not None:
                place = (float(meeting[0]), float(meeting[1]))
                side = "far" if place[1] > 0 else "near"
        elif players.get(frame) is not None:
            slot = players[frame]
            side = slot.split("_")[0]
            place = frames[frame]["positions"].get(slot)
        touches.append(Touch(frame, answer, side, place))

    result = dict(answers)
    for wall in inferred_walls(touches, probabilities[:, CLASS_OF_ANSWER["verre"]], start):
        frame = wall.bounce if wall.replaces_bounce else wall.frame
        if not wall.replaces_bounce and any(abs(frame - other) <= 3 for other in result):
            frame = max(frame, wall.bounce + 4)
        kind = "grillage" if material[frame - start] == MESH_WALL else "verre"
        if wall.replaces_bounce:
            result[frame] = kind
        else:
            result.setdefault(frame, kind)
    return dict(sorted(result.items()))


def ball_near(frame: int, shown: dict, path: dict, reach: int) -> tuple | None:
    """Return the ball at a contact, or at the nearest frame that has it within `reach`.

    The ball is often missing at the very frame of a contact.
    """
    for gap in range(reach + 1):
        for candidate in (frame - gap, frame + gap):
            ball = shown.get(candidate) or path.get(candidate)
            if ball is not None:
                return ball
    return None


def _verdict_on(label: str, ball, pose, surfaces) -> Verdict | None:
    """Return where the ray through the ball meets the surface the model chose.

    The ball is on the first surface the ray reaches.
    """
    origin, direction = pose.ray(ball)
    reached = []
    for surface in surfaces:
        is_floor, is_net = surface.name == "floor", surface.name == "net"
        if label == "SOL":
            wanted = is_floor
        elif label == "FILET":
            wanted = is_net
        else:
            wanted = not (is_floor or is_net)
        if not wanted:
            continue
        meeting = surface.intersect(origin, direction)
        if meeting is None:
            continue
        if not (is_floor or is_net) and not surface.contains(meeting, 0.30):
            continue
        reached.append((float(np.linalg.norm(meeting - origin)), surface, meeting))
    if not reached:
        return None
    _, surface, meeting = min(reached, key=lambda item: item[0])
    return Verdict(surface.name, meeting, surface.material_at(meeting), candidates=len(reached))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--start", type=int, default=16000)
    parser.add_argument("--frames", type=int, default=1800)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="score of the network below which the ball is not shown. Measured on an "
        "annotated minute of match: at 0.7 and 8 frames, the trajectories shown where "
        "no ball is annotated go from 222 to 36, for 97.5 %% of the right positions "
        "kept",
    )
    parser.add_argument(
        "--min-run",
        type=int,
        default=8,
        help="consecutive confident frames needed to show a trajectory",
    )
    parser.add_argument("--glow", type=int, default=30, help="frames a zone stays lit")
    parser.add_argument(
        "--hitter-glow",
        type=int,
        default=12,
        help="frames the striker stays lit. Shorter than a zone: the gesture lasts less "
        "long than a bounce takes to read",
    )
    parser.add_argument("--reuse", action="store_true", help="read the saved analysis again")
    parser.add_argument(
        "--contact-model",
        type=Path,
        help="learned contact model (scripts/train_contact_model.py); without it, the "
        "contacts are decided by the rules",
    )
    parser.add_argument(
        "--impact-patch",
        action="store_true",
        help="light only the point of impact, over about 1.5 m, instead of the whole "
        "zone touched",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    saved = args.out.with_name(args.out.stem + "_analysis.pkl")
    if args.reuse:
        analysis = pickle.loads(saved.read_bytes())
    else:
        print("pass 1: analysis", flush=True)
        analysis = analyse(args)
        saved.write_bytes(pickle.dumps(analysis))

    calibration = Calibration.load(args.calibration)
    if args.contact_model is not None:
        from .contact.learned import ContactModel

        path, shown, events, pose = learned_events(
            analysis, calibration, ContactModel.load(args.contact_model),
            whole_zone=not args.impact_patch,
        )
    else:
        path, shown, events, pose = build_events(analysis, calibration, args.threshold, args.min_run)
    drawn = smooth_path(shown, cuts=[e.frame for e in events])
    hidden = sum(1 for f in path if path[f] is not None and shown[f] is None)
    print(
        f"ball hidden on {hidden} frames for lack of confidence; "
        f"{len(events)} contacts shown",
        flush=True,
    )

    print("pass 2: rendering", flush=True)
    render(args.video, analysis, events, pose, drawn, args.out,
           analysis["start"], analysis["stop"], args.glow, args.hitter_glow)
    print(f"wrote {args.out}")


def render(
    video: Path, analysis: dict, events: list[ContactEvent], pose, drawn: dict, out: Path,
    start: int, stop: int, glow: int = 30, hitter_glow: int = 12, side=None,
    minimap: bool = True, labels: dict | None = None, colours: dict | None = None,
    backdrop: np.ndarray | None = None, tracked_only: bool = False,
) -> None:
    """Run the second pass: draw players, minimap, ball trail and lit contacts.

    Args:
        side: optional panel drawn to the right of the picture, as `side(frame)`
            returning an image of the video's height.
        minimap: paste the minimap in the picture's top-right corner.
        labels, colours: names and BGR colours of the players' boxes, by slot.
        backdrop: a picture drawn on instead of the broadcast.
        tracked_only: draw only the four tracked players; always so on a backdrop.
    """
    frames = analysis["frames"]
    court_map = Minimap(Court()) if minimap else None
    width, height = analysis["size"]
    if side is not None:
        width += side(start).shape[1]
    with VideoSource(video) as source, VideoWriter(
        out, source.metadata.fps, (width, height)
    ) as writer:
        pictures = (source.iter_frames(start=start, stop=stop + 1) if backdrop is None
                    else ((index, backdrop) for index in range(start, stop + 1)))
        for index, frame in pictures:
            data = frames.get(index, {})
            canvas = draw_people(frame, data.get("people", []), data.get("assignment", {}),
                                 labels=labels, colours=colours,
                                 tracked_only=tracked_only or backdrop is not None)
            for event in visible_events(events, index, glow):
                if event.zone is not None:
                    strength = 1.0 - (index - event.frame) / glow
                    canvas = draw_zone(canvas, event.zone, pose, strength)
            for event in visible_events(events, index, hitter_glow):
                if event.box is not None:
                    strength = 1.0 - (index - event.frame) / hitter_glow
                    box = following_box(event.box, data.get("people", []))
                    canvas = draw_hitter(canvas, box, strength)
            canvas = draw_ball(canvas, trail(drawn, index), [])
            if court_map is not None:
                canvas = paste_minimap(canvas, court_map.draw(data.get("positions", {})))
            if side is not None:
                canvas = np.hstack([canvas, side(index)])
            writer.write(canvas)


if __name__ == "__main__":
    main()
