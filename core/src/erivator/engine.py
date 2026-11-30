"""Run an ONNX upscaling model on images of any size, tile by tile.

Each tile is run together with ``tile_pad`` pixels of surrounding context, and only the
tile's own area is kept from the result. Tiles are written straight into the 8-bit output
array, so memory use stays close to the size of the output image.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import onnxruntime as ort

META_PREFIX = "erivator."
DEFAULT_TILE = 256
DEFAULT_TILE_PAD = 16

# Called with (tiles_done, tiles_total) after each tile.
TileProgress = Callable[[int, int], None]

DEVICES = ("cpu", "auto", "cuda", "dml", "coreml")
_DEVICE_PROVIDER = {
    "cuda": "CUDAExecutionProvider",
    "dml": "DmlExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
}
# Accelerators tried by device="auto", in order. CoreML is left out because it handles
# changing input sizes poorly.
_AUTO_ORDER = ("CUDAExecutionProvider", "DmlExecutionProvider")


def providers_for(device: str) -> list[str]:
    """ONNX Runtime execution providers for a device name, CPU always last."""
    available = ort.get_available_providers()
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if device == "auto":
        return [p for p in _AUTO_ORDER if p in available] + ["CPUExecutionProvider"]
    provider = _DEVICE_PROVIDER.get(device)
    if provider is None:
        raise ValueError(f"unknown device '{device}' (choose from {', '.join(DEVICES)})")
    if provider not in available:
        raise ValueError(
            f"device '{device}' is not available in this onnxruntime build "
            f"(available: {', '.join(available)})"
        )
    return [provider, "CPUExecutionProvider"]


class Upscaler:
    """An ONNX super-resolution model taking (1, 3, H, W) RGB in [0, 1].

    The scale, input size multiple, and default tile size come from the model's
    ``erivator.*`` metadata when present. Without metadata the scale is measured by running
    a small input.
    """

    def __init__(
        self,
        model_path: str | os.PathLike,
        *,
        device: str = "cpu",
        threads: int | None = None,
    ) -> None:
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=providers_for(device)
        )
        model_input = self.session.get_inputs()[0]
        self._input_name = model_input.name
        self._dtype = np.float16 if model_input.type == "tensor(float16)" else np.float32

        meta = {
            key.removeprefix(META_PREFIX): value
            for key, value in self.session.get_modelmeta().custom_metadata_map.items()
            if key.startswith(META_PREFIX)
        }
        self.name: str = meta.get("name") or Path(model_path).stem
        self.multiple_of: int = int(meta.get("multiple_of", 1))
        self.default_tile: int = int(meta.get("tile", DEFAULT_TILE))
        self.default_tile_pad: int = int(meta.get("tile_pad", DEFAULT_TILE_PAD))
        self.scale: int = int(meta["scale"]) if "scale" in meta else self._measure_scale()

    @property
    def providers(self) -> list[str]:
        return self.session.get_providers()

    def _measure_scale(self) -> int:
        side = 8 * self.multiple_of
        x = np.zeros((1, 3, side, side), self._dtype)
        (y,) = self.session.run(None, {self._input_name: x})
        if y.shape[2] % side or y.shape[3] % side or y.shape[2] != y.shape[3]:
            raise ValueError(f"cannot work out the model's scale from output shape {y.shape}")
        return y.shape[2] // side

    def _forward(self, pixels: np.ndarray) -> np.ndarray:
        """(h, w, 3) float32 in [0, 1] -> (h * scale, w * scale, 3) float32."""
        h, w = pixels.shape[:2]
        m = self.multiple_of
        pad_h, pad_w = -h % m, -w % m
        if pad_h or pad_w:
            pixels = np.pad(pixels, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        x = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=self._dtype)
        (y,) = self.session.run(None, {self._input_name: x})
        s = self.scale
        return y[0, :, : h * s, : w * s].transpose(1, 2, 0)

    def upscale(
        self,
        image: np.ndarray,
        *,
        tile: int | None = None,
        tile_pad: int | None = None,
        progress: TileProgress | None = None,
    ) -> np.ndarray:
        """Upscale an image array by ``self.scale``.

        ``image`` is (H, W, 3) RGB or (H, W) grayscale, as uint8, uint16, or float in
        [0, 1]. Returns (H * scale, W * scale, 3) uint8 RGB. ``tile`` is the tile size in
        input pixels (``0`` runs the whole image at once) and ``tile_pad`` the context
        around each tile; ``None`` uses the model's defaults.
        """
        h, w = image.shape[:2]
        s = self.scale
        out = np.empty((h * s, w * s, 3), np.uint8)
        for y, x, block in self.upscale_tiles(
            image, tile=tile, tile_pad=tile_pad, progress=progress
        ):
            out[y : y + block.shape[0], x : x + block.shape[1]] = block
        return out

    def upscale_tiles(
        self,
        image: np.ndarray,
        *,
        tile: int | None = None,
        tile_pad: int | None = None,
        progress: TileProgress | None = None,
    ) -> Iterator[tuple[int, int, np.ndarray]]:
        """Like :meth:`upscale`, but yield each finished tile as ``(y, x, block)``.

        ``block`` is uint8 RGB to be placed at output row ``y`` and column ``x``. Callers
        can write the tiles straight into their own output (a Pillow image, a file)
        instead of holding a second full-size array. ``progress`` is called after each
        tile has been taken.
        """
        if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
            raise ValueError(f"expected an (H, W, 3) or (H, W) array, got shape {image.shape}")
        if tile is None:
            tile = self.default_tile
        if tile_pad is None:
            tile_pad = self.default_tile_pad
        if tile < 0 or tile_pad < 0:
            raise ValueError("tile and tile_pad must not be negative")

        h, w = image.shape[:2]
        s = self.scale
        rows, cols = _spans(h, tile), _spans(w, tile)
        total, done = len(rows) * len(cols), 0
        m = self.multiple_of
        for y0, y1 in rows:
            for x0, x1 in cols:
                cy0, cy1 = _context(y0, y1, tile_pad, h, m)
                cx0, cx1 = _context(x0, x1, tile_pad, w, m)
                result = self._forward(_to_float(image[cy0:cy1, cx0:cx1]))
                oy, ox = (y0 - cy0) * s, (x0 - cx0) * s
                piece = result[oy : oy + (y1 - y0) * s, ox : ox + (x1 - x0) * s]
                yield y0 * s, x0 * s, _to_uint8(piece)
                done += 1
                if progress:
                    progress(done, total)


def _spans(length: int, tile: int) -> list[tuple[int, int]]:
    """Split ``length`` into near-equal spans no longer than ``tile`` (0 = one span)."""
    if tile == 0 or length <= tile:
        return [(0, length)]
    size = math.ceil(length / math.ceil(length / tile))
    return [(start, min(start + size, length)) for start in range(0, length, size)]


def _context(start: int, end: int, pad: int, length: int, multiple: int) -> tuple[int, int]:
    """The crop ``[lo, hi)`` that covers ``[start, end)`` plus ``pad`` pixels each side.

    ``lo`` is rounded down to a multiple of ``multiple`` so that models which fold pixels
    into blocks (pixel-unshuffle) see the same block grid as when the whole image is run;
    a crop starting on an odd column would group different pixels and change the result.
    ``hi`` is extended to keep the crop length a multiple where the image allows.
    """
    lo = max(start - pad, 0)
    lo -= lo % multiple
    hi = min(end + pad, length)
    hi = min(lo + math.ceil((hi - lo) / multiple) * multiple, length)
    return lo, hi


def _to_float(pixels: np.ndarray) -> np.ndarray:
    if pixels.dtype == np.uint8:
        x = pixels.astype(np.float32) / 255.0
    elif pixels.dtype == np.uint16:
        x = pixels.astype(np.float32) / 65535.0
    else:
        x = np.clip(pixels.astype(np.float32), 0.0, 1.0)
    if x.ndim == 2:
        x = np.repeat(x[:, :, None], 3, axis=2)
    return x


def _to_uint8(x: np.ndarray) -> np.ndarray:
    x = np.clip(x.astype(np.float32, copy=False), 0.0, 1.0)
    return (x * 255.0 + 0.5).astype(np.uint8)
