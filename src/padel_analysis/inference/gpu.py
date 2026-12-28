"""Moving pictures and answers between the processor and the graphics card, without waiting.

Work is queued on a stream; the processor prepares the next frame meanwhile and only waits
when it reads an answer. Without a graphics card, everything happens at once.
"""

import contextlib

import numpy as np
import torch


def new_stream(device: torch.device):
    """Return a stream of its own, or None on the processor."""
    return torch.cuda.Stream(device) if device.type == "cuda" else None


def on_stream(stream):
    return contextlib.nullcontext() if stream is None else torch.cuda.stream(stream)


def staged(picture: np.ndarray, device: torch.device) -> torch.Tensor:
    """Return the picture as a tensor ready to be sent without waiting."""
    tensor = torch.from_numpy(picture)
    return tensor.pin_memory() if device.type == "cuda" else tensor


class Answer:
    """A tensor on its way back; `numpy` waits for it."""

    def __init__(self, tensor: torch.Tensor) -> None:
        """Queue the copy on the current stream."""
        self._event = None
        if tensor.device.type != "cuda":
            self._host = tensor
            return
        self._host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
        self._host.copy_(tensor, non_blocking=True)
        # blocking: the waiting thread sleeps instead of keeping a core busy
        self._event = torch.cuda.Event(blocking=True)
        self._event.record()

    def numpy(self) -> np.ndarray:
        if self._event is not None:
            self._event.synchronize()
        return self._host.numpy()
