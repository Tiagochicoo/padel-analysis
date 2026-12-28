"""A heatmap network that answers the same protocol as the motion detector.

A narrow U-Net over three stacked frames, sized for a 4 GB card. Half precision is an
option rather than the default: it changes the scores slightly, and runs slower on a card
without tensor cores.
"""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..inference.backends import BACKENDS, TENSORRT, TORCH, TORCH_HALF
from ..inference.gpu import Answer, new_stream, on_stream, staged
from .candidates import Candidate
from .heatmap_data import stacked_indices


def _block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class BallHeatmapNet(nn.Module):
    """Stacked frames in, one heatmap out, at the resolution it was given."""

    def __init__(self, width: int = 16, stacked: int = 3) -> None:
        super().__init__()
        w = width
        self.down1 = _block(3 * stacked, w)
        self.down2 = _block(w, 2 * w)
        self.down3 = _block(2 * w, 4 * w)
        self.down4 = _block(4 * w, 8 * w)
        self.up3 = _block(12 * w, 4 * w)
        self.up2 = _block(6 * w, 2 * w)
        self.up1 = _block(3 * w, w)
        self.head = nn.Conv2d(w, 1, 1)
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        first = self.down1(x)
        second = self.down2(self.pool(first))
        third = self.down3(self.pool(second))
        fourth = self.down4(self.pool(third))
        x = self.up3(torch.cat([self.upsample(fourth), third], dim=1))
        x = self.up2(torch.cat([self.upsample(x), second], dim=1))
        x = self.up1(torch.cat([self.upsample(x), first], dim=1))
        return self.head(x)


def peaks_of(
    heatmap: np.ndarray,
    threshold: float = 0.1,
    suppression: int = 6,
    scale: tuple[float, float] = (1.0, 1.0),
    limit: int = 20,
) -> list[Candidate]:
    """Return the heatmap's local maxima, strongest first, in original frame pixels.

    Args:
        heatmap: the network's answer, already through a sigmoid.
        threshold: least value worth reporting.
        suppression: least distance in map pixels between two kept peaks.
        scale: (x, y) factors back to the original frame.
        limit: most candidates to return.
    """
    ys, xs = np.nonzero(heatmap >= threshold)
    if not len(ys):
        return []
    order = np.argsort(heatmap[ys, xs])[::-1]

    kept: list[Candidate] = []
    for position in order:
        y, x = float(ys[position]), float(xs[position])
        if any(abs(x - c.x / scale[0]) <= suppression
               and abs(y - c.y / scale[1]) <= suppression for c in kept):
            continue
        kept.append(
            Candidate(x * scale[0], y * scale[1], float(heatmap[int(y), int(x)]))
        )
        if len(kept) >= limit:
            break
    return kept


def meta_path(weights: Path) -> Path:
    """Return where the training settings of these weights are written.

    The best-validation weights share the file of their training run.
    """
    stem = Path(weights).stem.removesuffix("_best")
    return Path(weights).with_name(stem + "_meta.json")


class NetCandidates:
    """The candidate protocol of `candidates.py`, backed by a trained network."""

    def __init__(
        self,
        weights: Path,
        spacing: int = 3,
        width: int | None = None,
        size: tuple[int, int] | None = None,
        threshold: float = 0.1,
        suppression: int | None = None,
        limit: int = 20,
        device: str = "cuda",
        backend: str = TORCH,
        engines: Path | None = None,
    ) -> None:
        """Load the weights.

        Args:
            backend: one of `BACKENDS`.
            engines: where compiled TensorRT engines are kept.
        """
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}")
        meta_file = meta_path(weights)
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        if meta and meta["spacing"] != spacing:
            raise ValueError(
                f"these weights were trained with spacing {meta['spacing']}, not {spacing}"
            )
        # no companion file: earlier weights, trained at 640x360
        size = size or tuple(meta.get("size", (640, 360)))
        width = width or meta.get("width", 16)
        if size[0] % 8 or size[1] % 8:
            raise ValueError("the network needs a size whose sides are multiples of 8")
        # suppression is in map pixels, so it scales with the map width
        if suppression is None:
            suppression = round(6 * size[0] / 640)
        self.spacing = spacing
        self.size = size
        self.threshold = threshold
        self.suppression = suppression
        self.limit = limit
        self.device = device if torch.cuda.is_available() else "cpu"
        home = "cpu" if backend == TENSORRT else self.device
        self.net = BallHeatmapNet(width=width).to(home).eval()
        self.net.load_state_dict(
            torch.load(Path(weights), map_location=home, weights_only=True)
        )
        self.net.requires_grad_(False)
        self._backend = backend
        self._stream = new_stream(torch.device(self.device))
        self._engine = None
        if backend != TORCH:
            self.net.half()
        if backend == TORCH_HALF:
            self.net.to(memory_format=torch.channels_last)
        if backend == TENSORRT:
            from ..inference.tensorrt_engine import default_cache, load_or_build
            from ..pipeline.slices import sha256_of

            self._engine = load_or_build(
                engines or default_cache(), "ball", ["heatmap"], (1, 9, size[1], size[0]),
                lambda: self.net, weights=sha256_of(Path(weights)), width=width)

    def frames_needed(self, index: int) -> list[int]:
        return stacked_indices(index, self.spacing)

    def __call__(
        self, frames: dict[int, np.ndarray], index: int
    ) -> list[Candidate]:
        wanted = self.frames_needed(index)
        if any(frames.get(f) is None for f in wanted):
            return []
        return self.submit({f: self.prepare(frames[f]) for f in wanted}, index)()

    def prepare(self, frame: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]:
        """Return the frame at the size of the map, with its own; no use of the card."""
        import cv2

        return staged(cv2.resize(frame, self.size), torch.device(self.device)), frame.shape[:2]

    def submit(self, prepared: dict, index: int) -> Callable[[], list[Candidate]]:
        """Queue the frame at `index` and return the function that waits for its candidates.

        Args:
            prepared: what `prepare` returned, by frame.
        """
        wanted = self.frames_needed(index)
        if any(prepared.get(f) is None for f in wanted):
            return list
        with torch.inference_mode(), on_stream(self._stream):
            stack = torch.cat([prepared[f][0].to(self.device, non_blocking=True)
                               for f in wanted], dim=2)
            # a divisor held in a tensor: dividing by a plain number multiplies by its inverse
            # on a graphics card, which is not what the processor does
            tensor = stack.permute(2, 0, 1)[None].float() / torch.full(
                (), 255.0, device=self.device)
            if self._backend != TORCH:
                tensor = tensor.half()
            if self._backend == TORCH_HALF:
                tensor = tensor.to(memory_format=torch.channels_last)
            answer = self.net(tensor) if self._engine is None else self._engine(tensor)[0]
            heatmap = Answer(torch.sigmoid(answer[0, 0].float()))

        width, height = self.size
        rows, columns = prepared[index][1]
        return lambda: peaks_of(
            heatmap.numpy(),
            threshold=self.threshold,
            suppression=self.suppression,
            scale=(columns / width, rows / height),
            limit=self.limit,
        )


def load_stack(images: Sequence[np.ndarray]) -> torch.Tensor:
    """Return cached frames stacked into the tensor the network reads, values in [0, 1]."""
    stacked = np.concatenate(images, axis=2)
    return torch.from_numpy(stacked).permute(2, 0, 1).float().div_(255.0)
