from __future__ import annotations

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper, numpy_helper

from erivator.convert import apply_metadata
from erivator_server.app import create_app
from erivator_server.config import Settings


def _fake_model(path, name: str, scale: int = 4) -> None:
    """Nearest-neighbour upscale saved under a built-in model's name."""
    scales = numpy_helper.from_array(np.array([1, 1, scale, scale], np.float32), "scales")
    node = helper.make_node(
        "Resize",
        ["input", "", "scales"],
        ["output"],
        mode="nearest",
        coordinate_transformation_mode="asymmetric",
        nearest_mode="floor",
    )
    graph = helper.make_graph(
        [node],
        name,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, None, None])],
        initializer=[scales],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    apply_metadata(model, {"name": name, "scale": str(scale), "tile": "16", "tile_pad": "2"})
    onnx.save(model, str(path))


@pytest.fixture
def models_dir(tmp_path):
    folder = tmp_path / "models"
    folder.mkdir()
    _fake_model(folder / "general-x4.onnx", "general-x4")
    _fake_model(folder / "anime-x4.onnx", "anime-x4")
    return folder


@pytest.fixture
def make_settings(tmp_path, models_dir):
    def make(**overrides) -> Settings:
        values = {"data_dir": tmp_path / "data", "models_dir": models_dir}
        values.update(overrides)
        return Settings(**values)

    return make


@pytest.fixture
def make_client(make_settings):
    clients = []

    def make(**overrides) -> TestClient:
        client = TestClient(create_app(make_settings(**overrides)))
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()
