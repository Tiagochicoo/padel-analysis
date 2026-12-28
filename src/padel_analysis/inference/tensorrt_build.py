"""Compiling an exported network with TensorRT, in a process of its own.

Usage: python -m padel_analysis.inference.tensorrt_build model.onnx out.engine [level]

Compiling takes several gigabytes. PyTorch is not loaded here, and all the memory goes back
to the system when the process ends.
"""

import importlib
import importlib.util
import sys
from pathlib import Path

from ..io.atomic import write_bytes_atomically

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


def compile_engine(model: Path, target: Path, level: int) -> None:
    trt = tensorrt()
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    graph = builder.create_network()
    parser = trt.OnnxParser(graph, logger)
    if not parser.parse(Path(model).read_bytes()):
        raise RuntimeError("TensorRT cannot read the network: "
                           + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.builder_optimization_level = level
    engine = builder.build_serialized_network(graph, config)
    if engine is None:
        raise RuntimeError("TensorRT could not compile the network")
    write_bytes_atomically(target, bytes(engine))


if __name__ == "__main__":
    compile_engine(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
