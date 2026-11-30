"""Upscale a loaded image end to end: model, final scale, grayscale, and transparency.

Memory: tiles from the model are pasted straight into the result image, so the only
full-size buffer is that image (4 bytes per pixel for RGB or RGBA, 1 for grayscale), plus
the alpha mask when there is transparency. Measured peaks, without the model's own memory,
are in docs/PLAN.md.
"""

from __future__ import annotations

from PIL import Image, ImageColor, ImageOps

from .engine import TileProgress, Upscaler
from .imageio import LoadedImage

# 200 megapixels: about 0.8 GB for the RGB result image held in memory.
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
    flatten_onto: str | None = None,
    progress: TileProgress | None = None,
) -> Image.Image:
    """Upscale ``image`` and return a Pillow image (mode L, LA, RGB, or RGBA).

    ``scale`` is the final scale; by default the model's own. A different value runs the
    model and then resizes its result with Lanczos (for example 3x with a 4x model).
    Transparency is resized with Lanczos rather than run through the model.
    ``flatten_onto`` (a color such as ``"white"``) composites transparent images onto that
    color instead of keeping alpha, as JPEG needs; it is done in place, so it costs no
    extra full-size image.
    """
    model_scale = upscaler.scale
    final_scale = model_scale if scale is None else scale
    if final_scale <= 0:
        raise ValueError("scale must be positive")

    model_w, model_h = image.width * model_scale, image.height * model_scale
    out_w, out_h = output_size(image.width, image.height, final_scale)
    needed = max(model_w * model_h, out_w * out_h)
    if max_output_pixels and needed > max_output_pixels:
        raise ImageTooLarge(
            f"{image.width}x{image.height} at {final_scale}x needs {needed / 1e6:.0f} MP, "
            f"over the {max_output_pixels / 1e6:.0f} MP limit"
        )

    base_mode = "L" if image.grayscale else "RGB"
    keep_alpha = image.alpha is not None and flatten_onto is None
    resizing = (model_w, model_h) != (out_w, out_h)
    # With alpha and no resize, start in the alpha mode so putalpha() later fills the
    # alpha band in place instead of converting (copying) the whole image.
    canvas_mode = base_mode
    if keep_alpha and not resizing:
        canvas_mode = "LA" if image.grayscale else "RGBA"
    canvas = Image.new(canvas_mode, (model_w, model_h))

    tiles = upscaler.upscale_tiles(image.pixels, tile=tile, tile_pad=tile_pad, progress=progress)
    for y, x, block in tiles:
        piece = Image.fromarray(block)
        if image.grayscale:
            piece = piece.convert("L")
        canvas.paste(piece, (x, y))
        del piece, block

    if resizing:
        canvas = canvas.resize((out_w, out_h), Image.Resampling.LANCZOS)
    if image.alpha is not None:
        alpha = image.alpha.resize((out_w, out_h), Image.Resampling.LANCZOS)
        if keep_alpha:
            canvas.putalpha(alpha)
        else:
            # Blend toward the background where the image is transparent: paste the color
            # through the inverted alpha, in place.
            color = ImageColor.getcolor(flatten_onto, canvas.mode)
            canvas.paste(color, (0, 0, out_w, out_h), ImageOps.invert(alpha))
    return canvas
