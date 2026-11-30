"""Reading images into a form the model can use, and writing results.

Loading applies the EXIF orientation, separates transparency, keeps grayscale and 16-bit
images at their own precision, and remembers the ICC color profile so it can be written
back. EXIF metadata (camera data, GPS position) is not copied to the output.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageCms, ImageColor, ImageOps

FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}
# Largest width or height each encoder accepts (libjpeg stops at 65500, not 65535).
MAX_SIDE = {"JPEG": 65500, "WEBP": 16383}
_WEBP_MAX_SIDE = MAX_SIDE["WEBP"]
_JPEG_MAX_SIDE = MAX_SIDE["JPEG"]
# Converting from these color spaces to RGB makes the original ICC profile wrong.
_DROP_ICC_MODES = {"CMYK", "LAB", "HSV"}
_HIGH_DEPTH_MODES = {"I;16", "I;16L", "I;16B", "I;16N", "I", "F"}

ImageSource = str | os.PathLike | BinaryIO


@dataclass
class LoadedImage:
    pixels: np.ndarray
    """(H, W, 3) RGB or (H, W) grayscale; uint8, uint16 (16-bit), or float32 in [0, 1]."""
    alpha: Image.Image | None
    """Transparency as an "L" image, or None when the image is fully opaque."""
    icc_profile: bytes | None
    format: str | None
    """Format of the source file, such as "PNG" or "JPEG"."""

    @property
    def width(self) -> int:
        return self.pixels.shape[1]

    @property
    def height(self) -> int:
        return self.pixels.shape[0]

    @property
    def grayscale(self) -> bool:
        return self.pixels.ndim == 2


def load_image(source: ImageSource) -> LoadedImage:
    """Read an image file (or binary stream). Animated images use their first frame."""
    with Image.open(source) as im:
        fmt = im.format
        original_mode = im.mode
        icc = im.info.get("icc_profile")
        im = ImageOps.exif_transpose(im)
    if original_mode in _DROP_ICC_MODES:
        icc = None
    pixels, alpha = _split(im)
    return LoadedImage(pixels=pixels, alpha=alpha, icc_profile=icc or None, format=fmt)


def _split(im: Image.Image) -> tuple[np.ndarray, Image.Image | None]:
    mode = im.mode
    if mode in _HIGH_DEPTH_MODES:
        arr = np.asarray(im)
        if mode == "F":
            return np.clip(arr, 0.0, 1.0).astype(np.float32), None
        pixels = np.clip(arr, 0, 65535).astype(np.uint16)
        return pixels, _keyed_alpha(arr, im.info.get("transparency"))

    if mode == "1":
        im = im.convert("L")
    elif mode in ("P", "PA"):
        im = im.convert("RGBA" if mode == "PA" or "transparency" in im.info else "RGB")
    elif mode == "La":
        im = im.convert("LA")
    elif mode == "RGBa":
        im = im.convert("RGBA")
    elif mode in ("L", "RGB") and "transparency" in im.info:
        im = im.convert("LA" if mode == "L" else "RGBA")

    if im.mode == "L":
        return np.asarray(im), None
    if im.mode == "LA":
        return np.asarray(im.getchannel("L")), _real_alpha(im.getchannel("A"))
    if im.mode == "RGBA":
        return np.asarray(im.convert("RGB")), _real_alpha(im.getchannel("A"))
    if im.mode != "RGB":
        im = im.convert("RGB")
    return np.asarray(im), None


def _keyed_alpha(samples: np.ndarray, key) -> Image.Image | None:
    """Alpha for a PNG transparency key (tRNS): samples equal to ``key`` are transparent.

    Pillow cannot convert 16-bit grayscale to "LA", so the mask is built from the original
    samples, which also keeps them at full precision for the model.
    """
    if not isinstance(key, int):
        return None
    opaque = samples != key
    if opaque.all():
        return None
    return Image.fromarray(np.where(opaque, 255, 0).astype(np.uint8))


def _real_alpha(alpha: Image.Image) -> Image.Image | None:
    """Drop an alpha channel that is fully opaque everywhere."""
    return None if alpha.getextrema() == (255, 255) else alpha


def format_for(path: str | os.PathLike) -> str | None:
    return FORMATS.get(Path(path).suffix.lower())


def normalize_format(fmt: str) -> str:
    fmt = fmt.upper()
    if fmt == "JPG":
        fmt = "JPEG"
    if fmt not in ("PNG", "JPEG", "WEBP"):
        raise ValueError(f"unsupported output format '{fmt}' (use png, jpeg, or webp)")
    return fmt


def has_alpha(image: Image.Image) -> bool:
    return image.mode in ("RGBA", "LA")


def save_image(
    image: Image.Image,
    dest: str | os.PathLike | BinaryIO,
    *,
    fmt: str | None = None,
    quality: int = 95,
    icc_profile: bytes | None = None,
) -> str:
    """Write ``image`` and return the format used.

    The format comes from ``fmt`` or the file extension. JPEG has no transparency, so a
    transparent image is placed on a white background.
    """
    if fmt is None:
        if isinstance(dest, (str, os.PathLike)):
            fmt = format_for(dest)
        if fmt is None:
            raise ValueError("cannot tell the output format; give a .png, .jpg or .webp name")
    fmt = normalize_format(fmt)

    width, height = image.size
    params: dict = {}
    if icc_profile:
        params["icc_profile"] = icc_profile
    if fmt == "JPEG":
        if max(width, height) > _JPEG_MAX_SIDE:
            raise ValueError(f"JPEG images can be at most {_JPEG_MAX_SIDE} pixels per side")
        if has_alpha(image):
            image = _flatten(image)
        params["quality"] = quality
    elif fmt == "WEBP":
        if max(width, height) > _WEBP_MAX_SIDE:
            raise ValueError(
                f"WebP images can be at most {_WEBP_MAX_SIDE} pixels per side "
                f"(this one is {width}x{height}); use PNG or JPEG"
            )
        if image.mode in ("L", "LA"):
            image, rgb_profile = _gray_to_rgb(image, icc_profile)
            params.pop("icc_profile", None)
            if rgb_profile:
                params["icc_profile"] = rgb_profile
        params["quality"] = quality
    image.save(dest, format=fmt, **params)
    return fmt


def _gray_to_rgb(image: Image.Image, icc_profile: bytes | None) -> tuple[Image.Image, bytes | None]:
    """Turn an L/LA image into RGB/RGBA for formats without grayscale (WebP).

    A grayscale ICC profile does not describe RGB pixels, so with a profile the pixels are
    color-converted from it to sRGB and the sRGB profile is returned to embed. A profile
    that cannot be read is dropped rather than attached to pixels it does not describe.
    """
    rgb_mode = "RGBA" if image.mode == "LA" else "RGB"
    if not icc_profile:
        return image.convert(rgb_mode), None
    try:
        source = ImageCms.ImageCmsProfile(io.BytesIO(icc_profile))
        if source.profile.xcolor_space.strip() != "GRAY":
            return image.convert(rgb_mode), None
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
        rgb = ImageCms.profileToProfile(image.convert("L"), source, srgb, outputMode="RGB")
    except (ImageCms.PyCMSError, OSError, ValueError):
        return image.convert(rgb_mode), None
    if image.mode == "LA":
        rgb.putalpha(image.getchannel("A"))
    return rgb, srgb.tobytes()


def _flatten(image: Image.Image) -> Image.Image:
    """Composite onto white: paint white through the inverted alpha, in place on one copy
    (no separate background image)."""
    base_mode = "RGB" if image.mode == "RGBA" else "L"
    flat = image.convert(base_mode)
    # getcolor gives (255, 255, 255) for RGB; a bare 255 would mean red there.
    white = ImageColor.getcolor("white", base_mode)
    flat.paste(white, (0, 0, *image.size), ImageOps.invert(image.getchannel("A")))
    return flat
