"""Running a network with TensorRT, on the machine it is compiled on.

TensorRT 11 only builds strongly typed networks: the precision is the one of the exported
model, so the network is converted to half precision before its export. An engine is tied to
one graphics card and one TensorRT version; it is compiled on first use, which takes
minutes, then read from a cache.
"""

import hashlib
import importlib
import importlib.util
import io
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch

from ..io.atomic import write_bytes_atomically

RECIPE = 1
"""To increase whenever the export or the build options change."""
OPSET = 17
OLDEST = 11


def tensorrt():
    """Return the TensorRT module, also found where JetPack installs it.

    Raises:
        RuntimeError: when it is missing or too old.
    """
    try:
        module = importlib.import_module("tensorrt")
    except ImportError:
        module = _system_tensorrt()
    if int(module.__version__.split(".")[0]) < OLDEST:
        raise RuntimeError(f"TensorRT {module.__version__} is too old, {OLDEST} is needed")
    return module


def _system_tensorrt():
    """Load the system's bindings alone: a virtual environment does not see them, and
    showing it the whole system folder would change its other packages."""
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    for folder in (f"python{version}", "python3"):
        package = Path("/usr/lib") / folder / "dist-packages/tensorrt"
        if (package / "__init__.py").exists():
            spec = importlib.util.spec_from_file_location(
                "tensorrt", package / "__init__.py", submodule_search_locations=[str(package)])
            module = importlib.util.module_from_spec(spec)
            sys.modules["tensorrt"] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                del sys.modules["tensorrt"]
                raise
            return module
    raise RuntimeError("TensorRT is not installed for this Python")


def default_cache() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "padel-analysis" / "engines"


def engine_path(folder: Path, name: str, **identity) -> Path:
    """Return where the engine of exactly this network, card and version is kept."""
    identity = {**identity, "recipe": RECIPE, "tensorrt": tensorrt().__version__,
                "card": torch.cuda.get_device_name()}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return Path(folder) / f"{name}-{digest[:16]}.engine"


def build(network: torch.nn.Module, example: torch.Tensor, outputs: list[str],
          path: Path) -> None:
    """Compile the network, in the precision it is in, for inputs shaped like the example."""
    trt = tensorrt()
    print(f"compiling {path.name} with TensorRT, once: this takes minutes", file=sys.stderr,
          flush=True)
    began = time.perf_counter()
    model = io.BytesIO()
    with torch.no_grad():
        # the exporter based on torch.export needs onnxscript, which JetPack lacks
        torch.onnx.export(network, (example,), model, input_names=["input"],
                          output_names=outputs, opset_version=OPSET, dynamo=False)
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    graph = builder.create_network()
    parser = trt.OnnxParser(graph, logger)
    if not parser.parse(model.getvalue()):
        raise RuntimeError("TensorRT cannot read the network: "
                           + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    engine = builder.build_serialized_network(graph, builder.create_builder_config())
    if engine is None:
        raise RuntimeError("TensorRT could not compile the network")
    write_bytes_atomically(path, bytes(engine))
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
        network: returns the half-precision network, only called when compiling.
        identity: what else the engine depends on, such as the digest of the weights.
    """
    path = engine_path(folder, name, shape=list(example_shape), **identity)
    if not path.exists():
        example = torch.zeros(example_shape, dtype=torch.float16, device="cuda")
        build(network(), example, outputs, path)
        torch.cuda.empty_cache()
    return Engine(path, outputs)
