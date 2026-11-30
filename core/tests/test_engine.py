import numpy as np
import pytest

from erivator.engine import Upscaler, _spans, providers_for


def repeat(image: np.ndarray, scale: int) -> np.ndarray:
    return image.repeat(scale, axis=0).repeat(scale, axis=1)


def test_spans_cover_length_in_even_pieces():
    assert _spans(1000, 512) == [(0, 500), (500, 1000)]
    assert _spans(10, 0) == [(0, 10)]
    assert _spans(5, 8) == [(0, 5)]
    for length in (1, 7, 64, 333, 1025):
        for tile in (1, 3, 16, 100):
            spans = _spans(length, tile)
            assert spans[0][0] == 0 and spans[-1][1] == length
            assert all(a[1] == b[0] for a, b in zip(spans, spans[1:], strict=False))
            assert all(0 < end - start <= tile for start, end in spans)


def test_whole_image_matches_reference(nearest_model, rng):
    image = rng.integers(0, 256, (13, 17, 3), dtype=np.uint8)
    up = Upscaler(nearest_model(scale=2))
    assert up.scale == 2
    np.testing.assert_array_equal(up.upscale(image, tile=0), repeat(image, 2))


def test_tiles_with_context_match_whole_image(blur_model, rng):
    image = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
    up = Upscaler(blur_model(scale=2))
    whole = up.upscale(image, tile=0).astype(int)
    for tile in (8, 16, 20):
        tiled = up.upscale(image, tile=tile, tile_pad=1).astype(int)
        assert np.abs(tiled - whole).max() <= 1, tile
    # Without context the tile borders come out wrong, which is what tile_pad prevents.
    no_context = up.upscale(image, tile=8, tile_pad=0).astype(int)
    assert np.abs(no_context - whole).max() > 10


def test_tiles_keep_the_block_grid_of_the_whole_image(block_model, rng):
    up = Upscaler(block_model())
    image = rng.integers(0, 256, (19, 27, 3), dtype=np.uint8)
    whole = up.upscale(image, tile=0)
    # The model really depends on the grid: starting one pixel later changes the result.
    shifted = up.upscale(image[:, 1:], tile=0)
    assert not np.array_equal(shifted[:, :40], whole[:, 2:42])
    # 27 columns in tiles of 8 gives spans starting at 7, 14, 21; with odd padding too.
    for tile, pad in ((8, 0), (8, 3), (5, 1)):
        np.testing.assert_array_equal(up.upscale(image, tile=tile, tile_pad=pad), whole)


def test_progress_reports_every_tile(nearest_model):
    calls = []
    up = Upscaler(nearest_model())
    up.upscale(np.zeros((20, 20, 3), np.uint8), tile=8, progress=lambda d, t: calls.append((d, t)))
    assert calls == [(i, 9) for i in range(1, 10)]


def test_scale_is_measured_without_metadata(nearest_model):
    up = Upscaler(nearest_model(scale=3, metadata={}))
    assert up.scale == 3
    assert up.upscale(np.zeros((4, 5, 3), np.uint8)).shape == (12, 15, 3)


def test_input_is_padded_to_required_multiple(nearest_model, rng):
    path = nearest_model(scale=2, metadata={"scale": "2", "multiple_of": "4"})
    up = Upscaler(path)
    image = rng.integers(0, 256, (7, 9, 3), dtype=np.uint8)
    np.testing.assert_array_equal(up.upscale(image, tile=0), repeat(image, 2))


def test_grayscale_and_16_bit_input(nearest_model):
    up = Upscaler(nearest_model())
    gray16 = np.array([[0, 65535], [32768, 1000]], np.uint16)
    out = up.upscale(gray16)
    assert out.shape == (4, 4, 3)
    expected = np.rint(gray16 / 65535 * 255).astype(np.uint8)
    np.testing.assert_array_equal(out[::2, ::2, 0], expected)
    np.testing.assert_array_equal(out[..., 0], out[..., 2])


def test_float_input_is_clipped(nearest_model):
    up = Upscaler(nearest_model())
    out = up.upscale(np.array([[[-1.0, 0.5, 2.0]]], np.float32))
    assert out[0, 0].tolist() == [0, 128, 255]


def test_rejects_bad_shapes(nearest_model):
    up = Upscaler(nearest_model())
    with pytest.raises(ValueError):
        up.upscale(np.zeros((4, 4, 4), np.uint8))


def test_device_names():
    assert providers_for("cpu") == ["CPUExecutionProvider"]
    assert providers_for("auto")[-1] == "CPUExecutionProvider"
    with pytest.raises(ValueError):
        providers_for("tpu")
