"""Person detection and pose estimation with a single Ultralytics model.

Nothing downstream of this module sees an Ultralytics object, so the model can be
replaced without touching tracking, analytics or rendering.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..inference.backends import BACKENDS, TENSORRT, TORCH, TORCH_HALF
from .keypoints import LEFT_ANKLE, RIGHT_ANKLE

PERSON_CLASS = 0


@dataclass(frozen=True)
class PersonDetection:
    """One detected person on one frame, in image pixels."""

    bbox: np.ndarray  # (4,) x1 y1 x2 y2
    confidence: float
    keypoints: np.ndarray  # (17, 3) x, y, confidence, in COCO order

    def ankle_midpoint(self) -> np.ndarray:
        return (self.keypoints[LEFT_ANKLE, :2] + self.keypoints[RIGHT_ANKLE, :2]) / 2

    def ankle_confidence(self) -> float:
        """Return the weaker of the two ankle confidences."""
        return float(min(self.keypoints[LEFT_ANKLE, 2], self.keypoints[RIGHT_ANKLE, 2]))

    def bbox_bottom_centre(self) -> np.ndarray:
        x1, _, x2, y2 = self.bbox
        return np.array([(x1 + x2) / 2, y2])


def detections_from_arrays(
    boxes: np.ndarray,
    scores: np.ndarray,
    keypoints: np.ndarray,
    min_confidence: float = 0.25,
) -> list[PersonDetection]:
    """Build detections from raw model output arrays.

    Args:
        boxes: (N, 4) in xyxy pixels.
        scores: (N,) detection confidences.
        keypoints: (N, 17, 3) in COCO order.
    """
    detections: list[PersonDetection] = []
    for box, score, points in zip(boxes, scores, keypoints):
        if float(score) < min_confidence:
            continue
        detections.append(
            PersonDetection(
                bbox=np.asarray(box, dtype=np.float64),
                confidence=float(score),
                keypoints=np.asarray(points, dtype=np.float64),
            )
        )
    return detections


@dataclass(frozen=True)
class PreparedFrame:
    """A frame resized for the network, with the size it had."""

    picture: object
    size: tuple[int, int]


class PoseDetector:
    """A YOLO pose network behind a plain-array interface.

    `detect` does everything at once. `prepare`, meant for another thread, and `submit`,
    which returns before the answer is there, let the processor and the graphics card work
    at the same time.
    """

    def __init__(
        self,
        weights: str = "yolov8s-pose.pt",
        imgsz: int = 1600,
        min_confidence: float = 0.25,
        device: str = "cuda",
        backend: str = TORCH,
        engines: Path | None = None,
    ) -> None:
        """Load the model.

        Args:
            imgsz: inference resolution; below 1600 the far-court players are missed.
            backend: one of `BACKENDS`.
            engines: where compiled TensorRT engines are kept.
        """
        import torch
        from ultralytics import YOLO

        from ..inference.gpu import new_stream

        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}")
        self._weights = Path(weights)
        self._imgsz = imgsz
        self._min_confidence = min_confidence
        self._device = torch.device(device)
        self._backend = backend
        self._engines = engines
        self._stream = new_stream(self._device)
        self._network = YOLO(weights).model.fuse(verbose=False).eval().requires_grad_(False)
        if backend != TORCH:
            from .pose_decode import RawPose

            self._network = RawPose(self._network)
        self._ready: dict[tuple[int, int], object] = {}
        if backend != TENSORRT:
            self._network.to(self._device)
        if backend == TORCH_HALF:
            self._network.half().to(memory_format=torch.channels_last)

    def detect(self, frame: np.ndarray) -> list[PersonDetection]:
        return self.submit(self.prepare(frame))()

    def prepare(self, frame: np.ndarray, shape: tuple[int, int] | None = None) -> PreparedFrame:
        """Resize the frame as the network was trained to read it; no use of the card.

        Args:
            shape: (height, width) to fill exactly, instead of the smallest that fits the
                frame at the usual resolution.
        """
        from ultralytics.data.augment import LetterBox

        from ..inference.gpu import staged

        picture = LetterBox(shape or self._imgsz, auto=shape is None, stride=32)(image=frame)
        return PreparedFrame(staged(np.ascontiguousarray(picture), self._device),
                             frame.shape[:2])

    def submit(
        self, prepared: PreparedFrame, min_confidence: float | None = None
    ) -> Callable[[], list[PersonDetection]]:
        """Queue the frame and return the function that waits for its people.

        Args:
            min_confidence: another threshold than the detector's, for this frame.
        """
        import torch

        from ..inference.gpu import Answer, on_stream

        with torch.inference_mode(), on_stream(self._stream):
            picture = prepared.picture.to(self._device, non_blocking=True)
            # blue-green-red rows to red-green-blue planes
            picture = picture[None].permute(0, 3, 1, 2).flip(1).contiguous()
            size = tuple(picture.shape[2:])
            answer = Answer(self._placed(self._rows(picture, size), size, prepared.size))
        least = self._min_confidence if min_confidence is None else min_confidence
        return lambda: self._people(answer.numpy(), least)

    def _rows(self, picture, size: tuple[int, int]):
        """Return the best anchors as rows of box centre and size, score and joints."""
        import torch

        from .pose_decode import best_anchors, decode_raw

        if self._backend == TORCH:
            answer = self._network(torch.div(picture, 255))[0][0]
            return answer[:, best_anchors(answer[4])].T
        picture = torch.div(picture, 255).half()
        if self._backend == TENSORRT:
            raw = self._engine(tuple(picture.shape))(picture)
        else:
            raw = self._network(picture.to(memory_format=torch.channels_last))
        return decode_raw(*(tensor[0] for tensor in raw), size)

    def _engine(self, shape: tuple[int, ...]):
        """Return the engine for pictures of that shape, compiled the first time."""
        import ultralytics

        from ..inference.tensorrt_engine import default_cache, load_or_build
        from ..pipeline.slices import sha256_of
        from .pose_decode import RawPose

        if shape not in self._ready:
            self._ready[shape] = load_or_build(
                self._engines or default_cache(), "pose", RawPose.OUTPUTS, shape,
                self._network.half,
                weights=sha256_of(self._weights), ultralytics=ultralytics.__version__)
        return self._ready[shape]

    @staticmethod
    def _placed(rows, size: tuple[int, int], original: tuple[int, int]):
        """Return each row as its box in the resized picture, its score, then its box and
        its joints in the original one."""
        import torch
        from ultralytics.utils import ops

        half = rows[:, 2:4] / 2
        box = torch.cat([rows[:, :2] - half, rows[:, :2] + half], 1)
        joints = rows[:, 5:].reshape(len(rows), -1, 3).clone()
        placed = ops.scale_boxes(size, box.clone(), original)
        joints = ops.scale_coords(size, joints, original)
        return torch.cat([box, rows[:, 4:5], placed, joints.flatten(1)], 1)

    @staticmethod
    def _people(rows: np.ndarray, least: float) -> list[PersonDetection]:
        import torch
        from torchvision.ops import nms

        from .pose_decode import MOST_PEOPLE, OVERLAP

        rows = rows[rows[:, 4] > least]
        kept = nms(torch.from_numpy(rows[:, :4]), torch.from_numpy(rows[:, 4]), OVERLAP)
        rows = rows[kept.numpy()[:MOST_PEOPLE]]
        return detections_from_arrays(rows[:, 5:9], rows[:, 4],
                                      rows[:, 9:].reshape(len(rows), -1, 3),
                                      min_confidence=least)
