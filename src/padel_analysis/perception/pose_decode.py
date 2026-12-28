"""From the raw answers of a YOLO pose head to people, in single precision.

Half precision holds a coordinate beyond 1024 to the nearest pixel only. The convolutions
can run in half precision, but the positions are always computed here in single precision,
and only for the anchors worth decoding.
"""

from functools import lru_cache

import torch

BINS = 16
JOINTS = 17
STRIDES = (8, 16, 32)
OVERLAP = 0.5
MOST_PEOPLE = 1000
"""What the predictor of Ultralytics 8.4 does unless told otherwise, fixed here so that an
upgrade does not change the results."""
KEPT_ANCHORS = 1024
"""Anchors read per frame, best first. A person fills some twenty."""


@lru_cache(maxsize=4)
def anchors_of(height: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the (N, 2) centres, in cells, and the (N, 1) strides of every anchor."""
    centres, strides = [], []
    for stride in STRIDES:
        rows, columns = height // stride, width // stride
        ys, xs = torch.meshgrid(torch.arange(rows, device=device) + 0.5,
                                torch.arange(columns, device=device) + 0.5, indexing="ij")
        centres.append(torch.stack([xs, ys], -1).reshape(-1, 2))
        strides.append(torch.full((rows * columns, 1), float(stride), device=device))
    return torch.cat(centres), torch.cat(strides)


def best_anchors(scores: torch.Tensor, count: int = KEPT_ANCHORS) -> torch.Tensor:
    """Return the indices of the best scores, in the order of the anchors."""
    best = scores.topk(min(count, len(scores)), sorted=False).indices
    return best.sort().values


def decode_raw(boxes: torch.Tensor, scores: torch.Tensor, joints: torch.Tensor,
               size: tuple[int, int]) -> torch.Tensor:
    """Return rows of centre, width, height, score and joints for the best anchors.

    Args:
        boxes: (64, N) distance bins of the four sides.
        scores: (1, N) before the sigmoid.
        joints: (51, N) x, y and confidence before their decoding.
        size: (height, width) of the picture the network read.
    """
    kept = best_anchors(scores[0])
    centres, strides = anchors_of(*size, scores.device)
    centres, strides = centres[kept], strides[kept]
    bins = boxes[:, kept].float().T.reshape(-1, 4, BINS).softmax(-1)
    sides = bins @ torch.arange(BINS, dtype=torch.float32, device=scores.device)
    low, high = centres - sides[:, :2], centres + sides[:, 2:]
    points = joints[:, kept].float().T.reshape(-1, JOINTS, 3)
    places = (points[..., :2] * 2.0 + (centres - 0.5)[:, None]) * strides[:, None]
    points = torch.cat([places, points[..., 2:].sigmoid()], -1).flatten(1)
    return torch.cat([(low + high) / 2 * strides, (high - low) * strides,
                      scores[0, kept].float().sigmoid()[:, None], points], 1)


class RawPose(torch.nn.Module):
    """A YOLO pose network stopped before its decoding."""

    OUTPUTS = ["boxes", "scores", "joints"]

    def __init__(self, network: torch.nn.Module) -> None:
        """Wrap an Ultralytics pose network.

        Raises:
            ValueError: when its head does not decode like the one of YOLOv8.
        """
        super().__init__()
        head = network.model[-1]
        strides = tuple(int(s) for s in head.stride)
        if (type(head).__name__ != "Pose" or strides != STRIDES or head.nc != 1
                or head.reg_max != BINS or tuple(head.kpt_shape) != (JOINTS, 3)
                or getattr(head, "end2end", False)):
            raise ValueError("only a YOLOv8 or YOLO11 pose network with 17 joints runs in half "
                             "precision; use the torch backend")
        self.network = network

    def forward(self, picture: torch.Tensor) -> tuple[torch.Tensor, ...]:
        raw = self.network(picture)[1]
        if not isinstance(raw, dict):
            raise RuntimeError("half precision needs Ultralytics 8.4 or later")
        return raw["boxes"], raw["scores"], raw["kpts"]
