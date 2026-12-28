"""Analyse a recorded match of any length and write `match_data.json`.

The detection pass is cut into slices saved as soon as they are finished: after an
interruption, the same command goes on from the first missing slice.

Usage:
    python -m padel_analysis.match --video match.mp4 --calibration court.json --out DIR

Files in DIR: `match_data.json`, written last and only when everything succeeded;
`run.json`, the settings, the timings and the warnings; `slices/`, the saved detections.

Standard output holds one JSON object per line, each with an "event": start, warning,
progress, slice, done or error. Everything else goes to standard error.

Exit codes:
    0    match_data.json is complete
    1    unexpected failure
    2    bad input: arguments, video or weights
    3    bad calibration: unreadable, impossible, or too few visible points
    4    DIR belongs to a run with other inputs or settings, or is in use
    130  interrupted (SIGINT or SIGTERM); run the same command again to resume

What slicing loses: nothing at the borders. The ball net reads its neighbouring frames
across them, one tracker follows the players over all the slices, and contacts are read
on overlapping windows that ignore them. Only the last three frames of the video are
never analysed, because the ball net has nothing to look ahead to.
"""

import argparse
import contextlib
import importlib.metadata
import json
import resource
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .demo import SPACING, analyse
from .geometry.calibration import Calibration
from .geometry.calibration_check import MIN_VISIBLE_GROUND, check_calibration
from .inference.backends import BACKENDS, TENSORRT, TORCH
from .io.atomic import write_json_atomically
from .io.stage_timer import StageTimer
from .io.video_source import VideoMetadata, VideoSource
from .pipeline.slices import FORMAT, OtherRun, SliceStore, sha256_of, slice_ranges

# Where the source of this modified engine is published, as the AGPL asks.
SOURCE_URL = "https://github.com/Tiagochicoo/padel-analysis/tree/club-engine"

OK, FAILED, BAD_INPUT, BAD_CALIBRATION, OTHER_RUN, INTERRUPTED = 0, 1, 2, 3, 4, 130
SCHEMA_VERSION = "1.0"
SLICE_FRAMES = 1800
PROGRESS_FRAMES = 30
POSE_SIZE = 1600
TRAINED_FPS = (24.0, 36.0)
"""The ball and contact networks learned motion at 30 frames per second."""
REPOSITORY = Path(__file__).resolve().parents[2]


class Refused(Exception):
    """A run that cannot go on, with the exit code that says why."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class Reporter:
    """Writes the machine-readable lines, and remembers the warnings."""

    def __init__(self, stream) -> None:
        self._stream = stream
        self.warnings: list[str] = []

    def emit(self, event: str, **values) -> None:
        print(json.dumps({"event": event, **values}), file=self._stream, flush=True)

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        self.emit("warning", message=message)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--video", type=Path, required=True)
    result.add_argument("--calibration", type=Path, required=True)
    result.add_argument("--out", type=Path, required=True)
    result.add_argument("--weights", type=Path, default=REPOSITORY / "weights/ball_net.pt",
                        help="the ball net")
    result.add_argument("--contact-weights", type=Path,
                        default=REPOSITORY / "weights/contact_net.pt")
    result.add_argument("--pose-weights", type=Path, default=REPOSITORY / "yolov8s-pose.pt")
    result.add_argument("--start", type=int, default=0, help="first frame")
    result.add_argument("--frames", type=int, help="number of frames; to the end by default")
    result.add_argument("--slice-frames", type=int, default=SLICE_FRAMES)
    result.add_argument("--allow-poor-calibration", action="store_true",
                        help="go on with too few visible points; the output says so")
    result.add_argument("--restart", action="store_true",
                        help="discard the slices already in DIR")
    result.add_argument("--backend", choices=BACKENDS, default=TORCH,
                        help="how the two detection networks run: torch is the reference, the "
                             "others use half precision and change the results slightly; "
                             "tensorrt compiles the networks on first use, which takes minutes")
    result.add_argument("--engines", type=Path,
                        help="where compiled TensorRT engines are kept; in the user's cache by "
                             "default")
    result.add_argument("--pose-every", type=int, choices=range(1, SPACING + 1), default=1,
                        help="look for players on one frame out of N and interpolate the others")
    result.add_argument("--pose-size", type=int, default=POSE_SIZE,
                        help="longest side of the picture the player network reads; below "
                             f"{POSE_SIZE} the far players are missed more often")
    result.add_argument("--far-players", choices=("auto", "on", "off"), default="auto",
                        help="read the far half of the court a second time, enlarged; auto does "
                             "so when the calibration shows its players would be small")
    result.add_argument("--source-url", default=SOURCE_URL,
                        help="where the source code of this engine is offered")
    return result


def closer_look(args: argparse.Namespace, calibration: Calibration, metadata: VideoMetadata):
    """Return the part of the picture to read a second time for the far players, or None."""
    from .perception.far_half import SMALL, far_half, far_player_height

    size = (metadata.width, metadata.height)
    if args.far_players == "off" or (
            args.far_players == "auto"
            and far_player_height(calibration, size, args.pose_size) >= SMALL):
        return None
    return far_half(calibration, size)


def load_detectors(args: argparse.Namespace, calibration: Calibration, part):
    """Return the player detector and the ball net."""
    from .ball.heatmap_net import NetCandidates
    from .perception.pose_detector import PoseDetector

    how = {"backend": args.backend, "engines": args.engines}
    detector = PoseDetector(str(args.pose_weights), imgsz=args.pose_size, **how)
    if part is not None:
        from .perception.far_half import CloserLook
        from .perception.ground_point import AnkleMidpoint

        detector = CloserLook(detector, part, calibration, AnkleMidpoint())
    return (detector,
            NetCandidates(args.weights, spacing=SPACING, **how))


def detection_settings(args: argparse.Namespace, part=None) -> dict:
    """Return the options that change what the detection pass finds."""
    settings = {"backend": args.backend, "pose every": args.pose_every,
                "pose size": args.pose_size,
                "far half": None if part is None else [
                    part.left, part.top, part.right, part.bottom, *part.shape]}
    if args.backend == TENSORRT:
        from .inference.tensorrt_engine import tensorrt

        try:
            settings["backend"] = f"{TENSORRT} {tensorrt().__version__}"
        except RuntimeError as exc:
            raise Refused(BAD_INPUT, str(exc)) from exc
    return settings


def load_contact_model(path: Path):
    from .contact.learned import ContactModel

    return ContactModel.load(path)


def engine_version() -> str:
    """Return the installed version, with the commit when run from a repository."""
    version = importlib.metadata.version("padel-analysis")
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        described = subprocess.run(
            ["git", "-C", str(REPOSITORY), "describe", "--always", "--dirty", "--exclude", "*"],
            capture_output=True, text=True, check=True, timeout=10).stdout.strip()
        return f"{version}+g{described}"
    return version


def read_video(args: argparse.Namespace) -> VideoMetadata:
    """Return the video's metadata, having checked the requested range against it."""
    for path in (args.video, args.weights, args.contact_weights, args.pose_weights):
        if not path.is_file():
            raise Refused(BAD_INPUT, f"no such file: {path}")
    try:
        with VideoSource(args.video) as source:
            metadata = source.metadata
    except OSError as exc:
        raise Refused(BAD_INPUT, str(exc)) from exc
    # a missing rate reads as 0 or NaN
    if not 0 < metadata.fps < 1000 or metadata.frame_count <= 0 or metadata.width <= 0:
        raise Refused(BAD_INPUT, f"unreadable video properties: {metadata}")
    if args.slice_frames < 1:
        raise Refused(BAD_INPUT, "--slice-frames must be at least 1")
    if not 0 <= args.start < metadata.frame_count:
        raise Refused(BAD_INPUT, f"--start {args.start} is outside the video's "
                                 f"{metadata.frame_count} frames")
    if args.pose_size < 320:
        raise Refused(BAD_INPUT, "--pose-size must be at least 320")
    if args.frames is not None and args.frames < 1:
        raise Refused(BAD_INPUT, "--frames must be at least 1")
    return metadata


def read_calibration(args: argparse.Namespace, metadata: VideoMetadata, report: Reporter):
    """Return the calibration and its check, or refuse it."""
    try:
        calibration = Calibration.load(args.calibration)
        check = check_calibration(calibration, (metadata.width, metadata.height))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Refused(BAD_CALIBRATION, f"unusable calibration {args.calibration}: "
                                       f"{type(exc).__name__}: {exc}") from exc
    for message in check.warnings:
        report.warn(message)
    if not check.enough_points and not args.allow_poor_calibration:
        raise Refused(BAD_CALIBRATION,
                      f"{check.visible_ground} visible ground points, {MIN_VISIBLE_GROUND} are "
                      "needed; --allow-poor-calibration goes on regardless")
    return calibration, check


def detect(args, plan, store: SliceStore, report: Reporter, calibration, part) -> None:
    """Run the detection pass on every slice not saved yet."""
    done = {start for start, _ in plan if store.load(start) is not None}
    total = sum(count for _, count in plan)
    ready = sum(count for start, count in plan if start in done)
    report.emit("progress", stage="detect", done=ready, total=total, fps=None)
    if len(done) == len(plan):
        return
    detector, finder = load_detectors(args, calibration, part)
    began, fresh = time.perf_counter(), 0
    for start, count in plan:
        if start in done:
            continue

        def progress(inside: int, before: int = ready + fresh, new: int = fresh) -> None:
            if inside % PROGRESS_FRAMES == 0:
                rate = (new + inside) / (time.perf_counter() - began)
                report.emit("progress", stage="detect", done=before + inside, total=total,
                            fps=round(rate, 2))

        stages = StageTimer()
        slice_began = time.perf_counter()
        analysis = analyse(
            argparse.Namespace(video=args.video, calibration=args.calibration,
                               weights=args.weights, start=start, frames=count),
            detector=detector, finder=finder, stages=stages, progress=progress,
            keep_observations=True, pose_every=args.pose_every)
        analysis["seconds"] = {**stages.seconds, "slice": time.perf_counter() - slice_began}
        store.save(start, analysis)
        fresh += count
        report.emit("slice", start=start, frames=len(analysis["frames"]),
                    done=ready + fresh, total=total)


def saved_slices(plan, store: SliceStore, seconds: StageTimer, report: Reporter):
    """Yield the saved analyses in order, adding up the time each one took."""
    total = sum(count for _, count in plan)
    for start, _ in plan:
        report.emit("progress", stage="contacts", done=start - plan[0][0], total=total, fps=None)
        analysis = store.load(start)
        if analysis is None:
            raise RuntimeError(f"slice {store.path(start)} disappeared or was damaged")
        for stage, spent in analysis["seconds"].items():
            seconds.add(stage, spent)
        yield analysis


def run(args: argparse.Namespace, report: Reporter) -> None:
    """Analyse the video and write the files of `args.out`.

    Raises:
        Refused: with the exit code, when the inputs do not allow it.
    """
    began = time.perf_counter()
    stages = StageTimer()
    metadata = read_video(args)
    calibration, check = read_calibration(args, metadata, report)
    part = closer_look(args, calibration, metadata)
    if not TRAINED_FPS[0] <= metadata.fps <= TRAINED_FPS[1]:
        report.warn(f"the video has {metadata.fps:.2f} frames per second and the networks "
                    "were trained at 30: ball and contacts are less reliable")

    available = metadata.frame_count - args.start
    count = available if args.frames is None else min(args.frames, available)
    models = [args.pose_weights, args.weights, args.contact_weights]
    with stages.measure("hashing"):
        digests = [sha256_of(path) for path in models]
        from .ball.heatmap_net import meta_path

        meta = meta_path(args.weights)
        store = SliceStore(args.out / "slices", {
            "format": FORMAT,
            "video": sha256_of(args.video),
            "calibration": sha256_of(args.calibration),
            "pose weights": digests[0],
            "ball weights": digests[1],
            "ball weights settings": sha256_of(meta) if meta.exists() else None,
            "start": args.start,
            "frames": count,
            "slice frames": args.slice_frames,
            **detection_settings(args, part),
        })
    model = load_contact_model(args.contact_weights)
    target = args.out / "match_data.json"
    with store.locked():
        store.open(restart=args.restart)
        # what is there describes an earlier run until this one succeeds
        target.unlink(missing_ok=True)
        plan = slice_ranges(args.start, count, args.slice_frames)
        report.emit("start", frames=count, fps=metadata.fps, slices=len(plan))
        detect(args, plan, store, report, calibration, part)

        from .pipeline.match_data import describe, read_match

        with stages.measure("contacts"):
            result = read_match(saved_slices(plan, store, stages, report), args.start,
                                (metadata.width, metadata.height), calibration, model)
            measured = describe(result, metadata.fps, metadata.height)

        analysed = len(result.frames)
        if not analysed:
            raise Refused(BAD_INPUT, "no frame could be analysed: the video is shorter than "
                                     f"{SPACING + 1} frames or cannot be decoded")
        # the last frames of a video lack the look-ahead of the ball net
        expected = min(count, max(0, available - SPACING))
        if analysed < expected:
            report.warn(f"only {analysed} of {expected} frames could be decoded")
        version = engine_version()
        payload = {
            "schema_version": SCHEMA_VERSION,
            "engine": {
                "name": "padel-analysis", "version": version, "source_url": args.source_url,
                "models": [{"name": path.name, "sha256": digest}
                           for path, digest in zip(models, digests, strict=True)],
            },
            "video": {
                "filename": args.video.name, "fps": metadata.fps,
                "frame_count": metadata.frame_count, "width": metadata.width,
                "height": metadata.height,
                "duration_s": round(metadata.frame_count / metadata.fps, 3),
            },
            "calibration": {
                "points_used": check.points_used,
                "points_off_screen": check.points_off_screen,
                "reprojection_error_px": (None if check.ground_error_px is None
                                          else round(check.ground_error_px, 2)),
                "warnings": list(check.warnings),
            },
            **measured,
        }
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json_atomically(args.out / "run.json", {
            "engine_version": version,
            "settings": store.fingerprint,
            "first_frame": args.start,
            "frames_requested": count,
            "calibration_pose_error_px": round(check.pose_error_px, 2),
            "warnings": report.warnings,
            "seconds": {name: round(spent, 3) for name, spent in stages.seconds.items()},
            "seconds_this_process": round(time.perf_counter() - began, 3),
            "peak_rss_mb": round(peak / 1024, 1),
        }, indent=2)
        write_json_atomically(target, payload)
    report.emit("done", out=str(target), frames=analysed, contacts=len(payload["contacts"]),
                rallies=len(payload["rallies"]))


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    """Run the command and return its exit code."""
    args = parser().parse_args(argv)
    report = Reporter(sys.stdout)
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            run(args, report)
        return OK
    except Refused as exc:
        code, message = exc.code, str(exc)
    except OtherRun as exc:
        code, message = OTHER_RUN, str(exc)
    except KeyboardInterrupt:
        code, message = INTERRUPTED, "interrupted; run the same command again to resume"
    except Exception as exc:  # noqa: BLE001 - reported, with its traceback
        traceback.print_exc()
        code, message = FAILED, f"{type(exc).__name__}: {exc}"
    finally:
        signal.signal(signal.SIGTERM, previous)
    report.emit("error", code=code, message=message)
    return code


if __name__ == "__main__":
    sys.exit(main())
