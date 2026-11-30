"""Convert original Real-ESRGAN PyTorch weights into ONNX models.

Needs the optional ``convert`` dependencies (torch, onnx). Nothing else in erivator does.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

from .models import ModelError, ModelSpec

OPSET = 17
META_PREFIX = "erivator."

# Largest allowed difference between the PyTorch model and the exported ONNX model, on
# values in [0, 1]. Far below one 8-bit step (1/255).
_VERIFY_TOLERANCE = 1e-3


def metadata_for(spec: ModelSpec) -> dict[str, str]:
    """Metadata stored in the ONNX file and read back by :class:`erivator.engine.Upscaler`."""
    return {
        "name": spec.name,
        "scale": str(spec.scale),
        "multiple_of": str(spec.multiple_of),
        "tile": str(spec.tile),
        "tile_pad": str(spec.tile_pad),
        "license": spec.license,
        "source_sha256": spec.sha256,
    }


def apply_metadata(model, metadata: dict[str, str]) -> None:
    """Write ``metadata`` into an ``onnx.ModelProto`` under the ``erivator.`` prefix."""
    keep = [p for p in model.metadata_props if not p.key.startswith(META_PREFIX)]
    del model.metadata_props[:]
    model.metadata_props.extend(keep)
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key = META_PREFIX + key
        entry.value = value


def _load_state_dict(torch, weights_path: Path) -> dict:
    # weights_only=True refuses to unpickle anything but tensors and plain containers.
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        for key in ("params_ema", "params"):
            if key in state:
                return state[key]
    return state


def convert(
    spec: ModelSpec,
    weights_path: str | os.PathLike,
    out_path: str | os.PathLike,
    *,
    opset: int = OPSET,
    verify: bool = True,
) -> Path:
    """Export ``spec`` with the weights at ``weights_path`` to an ONNX file at ``out_path``.

    The ONNX model takes ``input`` of shape (1, 3, H, W) with RGB values in [0, 1] and any
    H and W (multiples of ``spec.multiple_of``), and returns ``output`` of shape
    (1, 3, H * scale, W * scale).
    """
    try:
        import onnx
        import torch
    except ImportError as e:
        raise ModelError(
            "converting models needs the optional dependencies: "
            "pip install 'erivator-core[convert]'"
        ) from e

    from . import _archs

    out_path = Path(out_path)
    model = _archs.build(spec.arch, spec.arch_params)
    model.load_state_dict(_load_state_dict(torch, Path(weights_path)), strict=True)
    model.eval()

    side = 32 * spec.multiple_of
    dummy = torch.rand(1, 3, side, side)
    tmp = out_path.with_name(out_path.name + ".part")
    try:
        with torch.no_grad(), warnings.catch_warnings():
            # The TorchScript-based exporter is deprecated but handles dynamic H/W simply.
            warnings.simplefilter("ignore", DeprecationWarning)
            torch.onnx.export(
                model,
                (dummy,),
                str(tmp),
                dynamo=False,
                input_names=["input"],
                output_names=["output"],
                opset_version=opset,
                dynamic_axes={
                    "input": {2: "height", 3: "width"},
                    "output": {2: "out_height", 3: "out_width"},
                },
            )
        onnx_model = onnx.load(str(tmp))
        apply_metadata(onnx_model, metadata_for(spec))
        onnx.checker.check_model(onnx_model)
        onnx.save(onnx_model, str(tmp))
        if verify:
            _verify_export(torch, model, tmp, spec)
        tmp.replace(out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return out_path


def _verify_export(torch, model, onnx_path: Path, spec: ModelSpec) -> None:
    """Run both models on a non-square input of a size not used during export."""
    import numpy as np
    import onnxruntime as ort

    m = spec.multiple_of
    x = torch.rand(1, 3, 20 * m, 13 * m, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        expected = model(x).numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    (actual,) = session.run(None, {"input": x.numpy()})
    if actual.shape != expected.shape:
        raise ModelError(f"exported model output shape {actual.shape} != {expected.shape}")
    diff = float(np.abs(actual - expected).max())
    if diff > _VERIFY_TOLERANCE:
        raise ModelError(f"exported model differs from PyTorch by {diff:.2e}")
