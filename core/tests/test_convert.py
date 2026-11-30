"""PyTorch-to-ONNX conversion, with small random networks of each architecture."""

import numpy as np
import pytest

from erivator.engine import Upscaler
from erivator.models import MODELS, ModelError, ModelSpec, fetch, sha256_file

try:
    import torch

    from erivator import _archs
except (ImportError, OSError) as e:  # OSError: torch present but its DLLs fail to load
    pytest.skip(f"PyTorch is not usable here: {e}", allow_module_level=True)


def small_spec(
    arch: str, params: dict, scale: int, multiple_of: int = 1, sha256: str = ""
) -> ModelSpec:
    return ModelSpec(
        name=f"test-{arch}-x{scale}",
        description="test",
        scale=scale,
        arch=arch,
        arch_params=params,
        url="https://example.invalid/test.pth",
        sha256=sha256,
        size_bytes=0,
        tile=64,
        tile_pad=8,
        multiple_of=multiple_of,
    )


SMALL = [
    ("srvgg", {"num_feat": 8, "num_conv": 2, "upscale": 4}, 4, 1),
    ("rrdb", {"scale": 4, "num_feat": 8, "num_block": 1, "num_grow_ch": 4}, 4, 1),
    ("rrdb", {"scale": 2, "num_feat": 8, "num_block": 1, "num_grow_ch": 4}, 2, 2),
]


@pytest.mark.parametrize(("arch", "params", "scale", "multiple_of"), SMALL)
def test_converted_model_matches_pytorch(tmp_path, arch, params, scale, multiple_of):
    torch.manual_seed(0)
    model = _archs.build(arch, params).eval()
    weights = tmp_path / "weights.pth"
    torch.save({"params_ema": model.state_dict()}, weights)
    spec = small_spec(arch, params, scale, multiple_of, sha256_file(weights))

    path = fetch(spec, tmp_path, source=weights)  # converts and verifies against PyTorch

    up = Upscaler(path)
    assert (up.scale, up.multiple_of, up.name) == (scale, multiple_of, spec.name)
    image = np.random.default_rng(0).random((10, 6, 3), dtype=np.float32)
    with torch.no_grad():
        x = torch.from_numpy(image.transpose(2, 0, 1)[None].copy())
        expected = model(x)[0].numpy().transpose(1, 2, 0)
    expected = (np.clip(expected, 0, 1) * 255 + 0.5).astype(np.uint8)
    actual = up.upscale(image, tile=0)
    assert actual.shape == (10 * scale, 6 * scale, 3)
    assert np.abs(actual.astype(int) - expected).max() <= 1


def test_wrong_checksum_is_refused(tmp_path):
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"something else")
    with pytest.raises(ModelError, match="checksum"):
        fetch(MODELS["general-x4"], tmp_path, source=weights)


@pytest.mark.parametrize("spec", MODELS.values(), ids=lambda s: s.name)
def test_built_in_architectures_have_expected_layers(spec):
    model = _archs.build(spec.arch, spec.arch_params)
    keys = model.state_dict().keys()
    if spec.arch == "srvgg":
        assert "body.0.weight" in keys and "body.1.weight" in keys
    else:
        assert {"conv_first.weight", "body.0.rdb1.conv1.weight", "conv_last.weight"} <= keys
