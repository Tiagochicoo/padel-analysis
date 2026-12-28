"""Running a network with TensorRT, on the machine it is compiled on.

TensorRT 11 only builds strongly typed networks: the precision is the one of the exported
model, so the network is converted to half precision before its export. An engine is tied to
one graphics card and one TensorRT version; it is compiled on first use, which takes
minutes, then read from a cache.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import torch

from .tensorrt_build import tensorrt

RECIPE = 1
"""To increase whenever the export or the build options change."""
OPSET = 17
LEVEL = 3
"""TensorRT's own default effort; less compiles faster and may run slower."""


def default_cache() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "padel-analysis" / "engines"


def engine_path(folder: Path, name: str, **identity) -> Path:
    """Return where the engine of exactly this network, card and version is kept."""
    identity = {**identity, "recipe": RECIPE, "tensorrt": tensorrt().__version__,
                "card": torch.cuda.get_device_name()}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return Path(folder) / f"{name}-{digest[:16]}.engine"


def build(network: torch.nn.Module, shape: tuple[int, ...], outputs: list[str],
          path: Path) -> None:
    """Compile a half-precision network for inputs of that shape.

    Raises:
        RuntimeError: when the network cannot be compiled, for lack of memory for instance.
    """
    print(f"compiling {path.name} with TensorRT, once: this takes minutes", file=sys.stderr,
          flush=True)
    began = time.perf_counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        model = Path(scratch) / "model.onnx"
        with torch.no_grad():
            # the exporter based on torch.export needs onnxscript, which JetPack lacks
            torch.onnx.export(network, (torch.zeros(shape, dtype=torch.float16),), str(model),
                              input_names=["input"], output_names=outputs,
                              opset_version=OPSET, dynamo=False)
        done = subprocess.run([sys.executable, "-m", f"{__package__}.tensorrt_build",
                               str(model), str(path), str(LEVEL)], stdout=sys.stderr, check=False)
    if done.returncode or not path.exists():
        raise RuntimeError(f"compiling {path.name} failed (exit code {done.returncode}): it needs "
                           "several gigabytes of free memory, so close other programs")
    print(f"compiled in {time.perf_counter() - began:.0f} s", file=sys.stderr, flush=True)


class Engine:
    """A compiled network. Its outputs are overwritten by the next run on its stream."""

    def __init__(self, path: Path, outputs: list[str]) -> None:
        trt = tensorrt()
        kinds = {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32}
        runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        self._engine = runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self._engine is None:
            raise RuntimeError(f"TensorRT cannot load {path}: delete it to compile it again")
        self._context = self._engine.create_execution_context()
        self._shape = tuple(self._engine.get_tensor_shape("input"))
        self._outputs = []
        for name in outputs:
            tensor = torch.empty(tuple(self._engine.get_tensor_shape(name)), device="cuda",
                                 dtype=kinds[self._engine.get_tensor_dtype(name)])
            self._context.set_tensor_address(name, tensor.data_ptr())
            self._outputs.append(tensor)

    def __call__(self, picture: torch.Tensor) -> list[torch.Tensor]:
        """Queue a run on the current stream."""
        if tuple(picture.shape) != self._shape:
            raise ValueError(f"the engine reads {self._shape}, not {tuple(picture.shape)}")
        picture = picture.contiguous()
        self._context.set_tensor_address("input", picture.data_ptr())
        if not self._context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT failed to run the network")
        return self._outputs


def load_or_build(folder: Path, name: str, outputs: list[str], example_shape: tuple[int, ...],
                  network: Callable[[], torch.nn.Module], **identity) -> Engine:
    """Return the engine from the cache, compiled first when it is not there.

    Args:
        network: returns the half-precision network on the processor, only called when
            compiling: the card and the processor share one memory on a Jetson.
        identity: what else the engine depends on, such as the digest of the weights.
    """
    path = engine_path(folder, name, shape=list(example_shape), **identity)
    if not path.exists():
        build(network(), example_shape, outputs, path)
    return Engine(path, outputs)
