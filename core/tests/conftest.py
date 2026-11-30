"""Tiny hand-built ONNX models, so tests run without downloading real ones."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from erivator.convert import apply_metadata


def _save(nodes, initializers, path: Path, metadata: dict | None) -> Path:
    graph = helper.make_graph(
        nodes,
        "test",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, None, None])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    if metadata:
        apply_metadata(model, metadata)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _resize(src: str, dst: str, scale: int):
    scales = numpy_helper.from_array(np.array([1, 1, scale, scale], np.float32), f"{dst}_scales")
    node = helper.make_node(
        "Resize",
        [src, "", scales.name],
        [dst],
        mode="nearest",
        coordinate_transformation_mode="asymmetric",
        nearest_mode="floor",
    )
    return node, scales


@pytest.fixture
def nearest_model(tmp_path):
    """Factory: an ONNX model that repeats each pixel ``scale`` times (exact, no context)."""

    def make(scale: int = 2, metadata: dict | None = None, name: str = "nearest") -> Path:
        node, scales = _resize("input", "output", scale)
        if metadata is None:
            metadata = {"name": name, "scale": str(scale)}
        return _save([node], [scales], tmp_path / f"{name}.onnx", metadata)

    return make


@pytest.fixture
def blur_model(tmp_path):
    """Factory: a 3x3 box blur followed by a nearest-neighbour upscale.

    Each output pixel depends on its neighbours, so tiling without context visibly changes
    the result at tile borders, and one pixel of context makes it exact again.
    """

    def make(scale: int = 2) -> Path:
        weight = numpy_helper.from_array(np.full((3, 1, 3, 3), 1 / 9, np.float32), "w")
        conv = helper.make_node(
            "Conv", ["input", "w"], ["blurred"], group=3, kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        )
        resize, scales = _resize("blurred", "output", scale)
        return _save(
            [conv, resize],
            [weight, scales],
            tmp_path / "blur.onnx",
            {"name": "blur", "scale": str(scale)},
        )

    return make


@pytest.fixture
def block_model(tmp_path):
    """Factory: averages each 2x2 block, then repeats it 4x (net scale 2).

    Like a pixel-unshuffle network, its result depends on where the 2x2 grid starts, so
    tiles must start on even coordinates to match running the whole image.
    """

    def make() -> Path:
        pool = helper.make_node(
            "AveragePool", ["input"], ["pooled"], kernel_shape=[2, 2], strides=[2, 2]
        )
        resize, scales = _resize("pooled", "output", 4)
        return _save(
            [pool, resize],
            [scales],
            tmp_path / "block.onnx",
            {"name": "block", "scale": "2", "multiple_of": "2"},
        )

    return make


@pytest.fixture
def rng():
    return np.random.default_rng(1234)
