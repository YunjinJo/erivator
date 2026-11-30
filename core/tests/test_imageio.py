import io

import numpy as np
import pytest
from gray_icc import gray_profile
from PIL import Image, ImageCms

from erivator.engine import Upscaler
from erivator.imageio import load_image, save_image
from erivator.pipeline import ImageTooLarge, upscale_image


def roundtrip(image: Image.Image, fmt: str = "PNG", **params) -> io.BytesIO:
    buf = io.BytesIO()
    image.save(buf, format=fmt, **params)
    buf.seek(0)
    return buf


def test_exif_orientation_is_applied():
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    src = roundtrip(Image.new("RGB", (20, 10), "red"), "JPEG", exif=exif.tobytes())
    loaded = load_image(src)
    assert (loaded.width, loaded.height) == (10, 20)
    assert loaded.format == "JPEG"


def test_transparency_is_kept_only_when_used():
    rgba = Image.new("RGBA", (4, 4), (10, 20, 30, 255))
    assert load_image(roundtrip(rgba)).alpha is None
    rgba.putpixel((0, 0), (10, 20, 30, 0))
    loaded = load_image(roundtrip(rgba))
    assert loaded.alpha is not None and loaded.alpha.getpixel((0, 0)) == 0
    assert loaded.pixels.shape == (4, 4, 3)


def test_palette_with_transparency_becomes_alpha():
    pal = Image.new("P", (4, 4), 0)
    pal.putpalette([0, 0, 0, 255, 255, 255])
    pal.putpixel((1, 1), 1)
    loaded = load_image(roundtrip(pal, transparency=0))
    assert loaded.alpha is not None
    assert loaded.alpha.getpixel((1, 1)) == 255 and loaded.alpha.getpixel((0, 0)) == 0


def test_grayscale_and_16_bit():
    gray = load_image(roundtrip(Image.new("L", (3, 2), 7)))
    assert gray.grayscale and gray.pixels.dtype == np.uint8
    deep = Image.fromarray(np.array([[0, 65535], [1000, 40000]], np.uint16))
    loaded = load_image(roundtrip(deep))
    assert loaded.grayscale and loaded.pixels.dtype == np.uint16
    assert loaded.pixels.max() == 65535
    assert loaded.alpha is None


def test_16_bit_transparency_key_becomes_alpha(nearest_model):
    deep = Image.fromarray(np.array([[0, 1000], [1000, 40000]], np.uint16))
    loaded = load_image(roundtrip(deep, transparency=1000))
    assert loaded.pixels.dtype == np.uint16 and loaded.pixels[1, 1] == 40000
    assert loaded.alpha is not None
    assert [loaded.alpha.getpixel(p) for p in ((0, 0), (1, 0), (0, 1), (1, 1))] == [255, 0, 0, 255]

    result = upscale_image(loaded, Upscaler(nearest_model(scale=2)))
    assert result.mode == "LA" and result.getpixel((3, 0))[1] == 0


def test_icc_profile_kept_but_dropped_after_cmyk_conversion():
    icc = b"not-a-real-profile"
    assert load_image(roundtrip(Image.new("RGB", (2, 2)), icc_profile=icc)).icc_profile == icc
    cmyk = load_image(roundtrip(Image.new("CMYK", (2, 2)), "JPEG", icc_profile=icc))
    assert cmyk.icc_profile is None and cmyk.pixels.shape == (2, 2, 3)


def test_jpeg_output_flattens_transparency_on_white():
    # Left 8x8 block transparent, right 8x8 block opaque black: JPEG codes the two
    # blocks separately, so neither bleeds into the other.
    image = Image.new("RGBA", (16, 8), (0, 0, 0, 0))
    image.paste((0, 0, 0, 255), (8, 0, 16, 8))
    buf = io.BytesIO()
    assert save_image(image, buf, fmt="jpg") == "JPEG"
    out = Image.open(buf)
    assert out.mode == "RGB"
    assert all(c > 240 for c in out.getpixel((3, 3)))  # white, not red
    assert all(c < 15 for c in out.getpixel((12, 3)))

    gray = Image.new("LA", (16, 8), (0, 0))
    buf = io.BytesIO()
    save_image(gray, buf, fmt="jpeg")
    assert Image.open(buf).getpixel((3, 3)) > 240


def _profile_space(image: Image.Image) -> str | None:
    icc = image.info.get("icc_profile")
    if not icc:
        return None
    return ImageCms.ImageCmsProfile(io.BytesIO(icc)).profile.xcolor_space.strip()


def test_webp_converts_grayscale_profile_to_srgb():
    # A linear (gamma 1.0) gray profile: mid gray 128 is much lighter once encoded as sRGB.
    gray_icc = gray_profile(gamma=1.0)
    for mode, color in (("L", 128), ("LA", (128, 100))):
        buf = io.BytesIO()
        save_image(Image.new(mode, (4, 4), color), buf, fmt="webp", icc_profile=gray_icc)
        out = Image.open(buf)
        assert _profile_space(out) == "RGB"
        r, g, b = out.getpixel((1, 1))[:3]
        assert 180 <= r <= 195 and abs(r - g) <= 2 and abs(r - b) <= 2
        if mode == "LA":
            assert out.mode == "RGBA" and abs(out.getpixel((1, 1))[3] - 100) <= 2

    # PNG keeps grayscale pixels with their own profile.
    buf = io.BytesIO()
    save_image(Image.new("L", (4, 4), 128), buf, fmt="png", icc_profile=gray_icc)
    assert _profile_space(Image.open(buf)) == "GRAY"


def test_webp_drops_an_unreadable_grayscale_profile():
    buf = io.BytesIO()
    save_image(Image.new("L", (4, 4), 128), buf, fmt="webp", icc_profile=b"not-a-profile")
    out = Image.open(buf)
    assert _profile_space(out) is None and abs(out.getpixel((1, 1))[0] - 128) <= 2


def test_save_rejects_impossible_outputs(tmp_path):
    with pytest.raises(ValueError, match="WebP"):
        save_image(Image.new("RGB", (16384, 1)), io.BytesIO(), fmt="webp")
    with pytest.raises(ValueError, match="format"):
        save_image(Image.new("RGB", (1, 1)), tmp_path / "out.tiff")


def test_pipeline_keeps_mode_and_transparency(nearest_model):
    up = Upscaler(nearest_model(scale=2))
    rgba = Image.new("RGBA", (5, 3), (200, 100, 50, 255))
    rgba.putpixel((0, 0), (200, 100, 50, 0))
    result = upscale_image(load_image(roundtrip(rgba)), up)
    assert result.mode == "RGBA" and result.size == (10, 6)
    assert result.getpixel((9, 5)) == (200, 100, 50, 255)

    gray = upscale_image(load_image(roundtrip(Image.new("L", (5, 3), 90))), up)
    assert gray.mode == "L" and gray.getpixel((0, 0)) == 90


def test_pipeline_result_matches_engine_output(blur_model, rng):
    # Tiles are pasted into the Pillow image one by one; the result must equal the array.
    up = Upscaler(blur_model(scale=2))
    pixels = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
    loaded = load_image(roundtrip(Image.fromarray(pixels)))
    expected = up.upscale(loaded.pixels, tile=8, tile_pad=1)
    result = upscale_image(loaded, up, tile=8, tile_pad=1)
    np.testing.assert_array_equal(np.asarray(result), expected)


def test_pipeline_flattens_transparency_in_place(nearest_model):
    up = Upscaler(nearest_model(scale=2))
    rgba = Image.new("RGBA", (4, 2), (0, 0, 0, 255))
    rgba.putpixel((0, 0), (0, 0, 0, 0))
    rgba.putpixel((1, 0), (0, 0, 0, 128))
    loaded = load_image(roundtrip(rgba))
    result = upscale_image(loaded, up, flatten_onto="white")
    assert result.mode == "RGB" and result.size == (8, 4)
    assert result.getpixel((0, 0)) == (255, 255, 255)  # transparent -> white
    assert result.getpixel((7, 3)) == (0, 0, 0)  # opaque stays
    # Black blended toward white by the (Lanczos-resized) alpha: 255 - alpha everywhere.
    alpha = np.asarray(loaded.alpha.resize((8, 4), Image.Resampling.LANCZOS)).astype(int)
    grey = np.asarray(result).astype(int)
    assert np.abs(grey - (255 - alpha)[:, :, None]).max() <= 1

    gray = Image.new("LA", (2, 1), (0, 0))
    flat = upscale_image(load_image(roundtrip(gray)), up, flatten_onto="white")
    assert flat.mode == "L" and flat.getpixel((0, 0)) == 255


def test_pipeline_final_scale_and_limit(nearest_model):
    up = Upscaler(nearest_model(scale=2))
    image = load_image(roundtrip(Image.new("RGB", (10, 7))))
    assert upscale_image(image, up, scale=1.5).size == (15, 10)
    assert upscale_image(image, up, scale=3).size == (30, 21)
    with pytest.raises(ImageTooLarge):
        upscale_image(image, up, max_output_pixels=100)
    with pytest.raises(ValueError):
        upscale_image(image, up, scale=0)
