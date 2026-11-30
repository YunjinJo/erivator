"""Upscale a loaded image end to end: model, final scale, grayscale, and transparency."""

from __future__ import annotations

from PIL import Image

from .engine import TileProgress, Upscaler
from .imageio import LoadedImage

# 200 megapixels: about 600 MB for an 8-bit RGB result held in memory.
DEFAULT_MAX_OUTPUT_PIXELS = 200_000_000


class ImageTooLarge(ValueError):
    """The result would be larger than the allowed number of pixels."""


def output_size(width: int, height: int, scale: float) -> tuple[int, int]:
    return max(1, round(width * scale)), max(1, round(height * scale))


def upscale_image(
    image: LoadedImage,
    upscaler: Upscaler,
    *,
    scale: float | None = None,
    tile: int | None = None,
    tile_pad: int | None = None,
    max_output_pixels: int | None = DEFAULT_MAX_OUTPUT_PIXELS,
    progress: TileProgress | None = None,
) -> Image.Image:
    """Upscale ``image`` and return a Pillow image (mode L, LA, RGB, or RGBA).

    ``scale`` is the final scale; by default the model's own. A different value runs the
    model and then resizes its result with Lanczos (for example 3x with a 4x model).
    Transparency is resized with Lanczos rather than run through the model.
    """
    model_scale = upscaler.scale
    final_scale = model_scale if scale is None else scale
    if final_scale <= 0:
        raise ValueError("scale must be positive")

    model_pixels = image.width * model_scale * image.height * model_scale
    out_w, out_h = output_size(image.width, image.height, final_scale)
    if max_output_pixels and max(model_pixels, out_w * out_h) > max_output_pixels:
        raise ImageTooLarge(
            f"{image.width}x{image.height} at {final_scale}x needs "
            f"{max(model_pixels, out_w * out_h) / 1e6:.0f} MP, "
            f"over the {max_output_pixels / 1e6:.0f} MP limit"
        )

    rgb = upscaler.upscale(image.pixels, tile=tile, tile_pad=tile_pad, progress=progress)
    result = Image.fromarray(rgb)
    if image.grayscale:
        result = result.convert("L")
    if result.size != (out_w, out_h):
        result = result.resize((out_w, out_h), Image.Resampling.LANCZOS)
    if image.alpha is not None:
        result.putalpha(image.alpha.resize((out_w, out_h), Image.Resampling.LANCZOS))
    return result
