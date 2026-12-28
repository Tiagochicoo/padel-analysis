"""The cache of compiled engines and the failures of a compilation, without TensorRT."""

from types import SimpleNamespace

import pytest
import torch

from padel_analysis.inference import tensorrt_engine


@pytest.fixture
def card(monkeypatch):
    version = SimpleNamespace(__version__="11.4")
    monkeypatch.setattr(tensorrt_engine, "tensorrt", lambda: version)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "card")
    return version


def test_an_engine_is_kept_apart_from_those_of_other_settings(card, tmp_path):
    def where(**identity):
        return tensorrt_engine.engine_path(tmp_path, "pose", **identity)

    usual = where(weights="a", shape=[1, 3, 928, 1600])
    assert usual == where(shape=[1, 3, 928, 1600], weights="a")
    assert usual != where(weights="b", shape=[1, 3, 928, 1600])
    assert usual != where(weights="a", shape=[1, 3, 736, 1280])
    card.__version__ = "11.5"
    assert usual != where(weights="a", shape=[1, 3, 928, 1600])


def test_a_cached_engine_is_not_compiled_again(card, tmp_path, monkeypatch):
    built = []

    def build(network, shape, outputs, path):
        built.append((network, shape))
        path.write_bytes(b"engine")
    monkeypatch.setattr(tensorrt_engine, "build", build)
    monkeypatch.setattr(tensorrt_engine, "Engine", lambda path, outputs: path.read_bytes())
    for _ in range(2):
        found = tensorrt_engine.load_or_build(
            tmp_path, "ball", ["heatmap"], (1, 9, 360, 640), lambda: "network", weights="a")
        assert found == b"engine"
    assert built == [("network", (1, 9, 360, 640))]


def test_a_failed_compilation_says_so_and_leaves_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.onnx, "export", lambda *args, **kwargs: None)
    monkeypatch.setattr(tensorrt_engine.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(returncode=-9))
    with pytest.raises(RuntimeError, match="free memory"):
        tensorrt_engine.build(torch.nn.Identity(), (1, 1), ["out"], tmp_path / "x.engine")
    assert list(tmp_path.iterdir()) == []
