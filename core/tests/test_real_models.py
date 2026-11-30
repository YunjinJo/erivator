"""Checks against the real models. Skipped unless the model is installed locally
(``erivator models fetch <name>``)."""

import numpy as np
import pytest

from erivator.engine import Upscaler
from erivator.models import MODELS, models_dir


def installed(name: str):
    path = models_dir() / MODELS[name].filename
    if not path.is_file():
        pytest.skip(f"{name} is not installed")
    return path


def test_default_context_hides_tile_borders():
    up = Upscaler(installed("general-x4"))
    assert up.default_tile_pad == MODELS["general-x4"].tile_pad
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:128, 0:128]
    base = np.stack([xx * 3, yy * 2, (xx + yy) * 1.5], axis=2) % 256
    image = np.clip(base + rng.normal(0, 8, base.shape), 0, 255).astype(np.uint8)

    whole = up.upscale(image, tile=0).astype(int)
    tiled = up.upscale(image, tile=40).astype(int)  # uses the model's default context
    diff = np.abs(tiled - whole)
    # Measured: mean 0.03-0.04, max 3-4 on noise and on a photo.
    assert diff.mean() < 0.1
    assert diff.max() <= 6
