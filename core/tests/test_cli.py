import os

from PIL import Image

from erivator.cli import main


def make_image(path, size=(6, 4), color=(10, 200, 30)):
    Image.new("RGB", size, color).save(path)
    return path


def test_upscale_writes_next_to_input_by_default(tmp_path, nearest_model):
    model = nearest_model(scale=2)
    src = make_image(tmp_path / "photo.png")
    assert main(["upscale", str(src), "--model", str(model)]) == 0
    out = Image.open(tmp_path / "photo_x2.png")
    assert out.size == (12, 8) and out.getpixel((11, 7)) == (10, 200, 30)


def test_upscale_to_named_file_and_format(tmp_path, nearest_model):
    model = nearest_model(scale=2)
    src = make_image(tmp_path / "a.png")
    dest = tmp_path / "result.webp"
    assert main(["upscale", str(src), "-o", str(dest), "-m", str(model), "-s", "1.5"]) == 0
    out = Image.open(dest)
    assert out.format == "WEBP" and out.size == (9, 6)


def test_upscale_many_into_folder(tmp_path, nearest_model):
    model = nearest_model(scale=2)
    sources = [make_image(tmp_path / f"{n}.png") for n in ("one", "two")]
    folder = tmp_path / "out"
    args = ["upscale", *map(str, sources), "-o", str(folder), "-m", str(model), "-f", "jpeg"]
    assert main(args) == 0
    assert sorted(p.name for p in folder.iterdir()) == ["one_x2.jpg", "two_x2.jpg"]


def test_upscale_reports_bad_input_and_continues(tmp_path, nearest_model, capsys):
    model = nearest_model(scale=2)
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    good = make_image(tmp_path / "good.png")
    assert main(["upscale", str(bad), str(good), "-m", str(model)]) == 1
    assert "broken.png" in capsys.readouterr().err
    assert (tmp_path / "good_x2.png").exists()


def test_refuses_to_overwrite_input(tmp_path, nearest_model, capsys):
    model = nearest_model(scale=2)
    src = make_image(tmp_path / "a.png")
    before = src.read_bytes()
    assert main(["upscale", str(src), "-o", str(src), "-m", str(model)]) == 2
    assert "overwrite input" in capsys.readouterr().err
    assert src.read_bytes() == before


def test_refuses_batch_where_a_result_replaces_a_later_input(tmp_path, nearest_model, capsys):
    model = nearest_model(scale=2)
    first = make_image(tmp_path / "photo.png", color=(255, 0, 0))
    second = make_image(tmp_path / "photo_x2.png", color=(0, 0, 255))
    before = second.read_bytes()
    assert main(["upscale", str(first), str(second), "-m", str(model)]) == 2
    assert "overwrite input" in capsys.readouterr().err
    assert second.read_bytes() == before
    assert not (tmp_path / "photo_x2_x2.png").exists()


def test_refuses_output_that_is_a_hard_link_to_an_input(tmp_path, nearest_model, capsys):
    model = nearest_model(scale=2)
    src = make_image(tmp_path / "photo.png")
    os.link(src, tmp_path / "photo_x2.png")  # the default output name, same file data
    before = src.read_bytes()
    assert main(["upscale", str(src), "-m", str(model)]) == 2
    assert "overwrite input" in capsys.readouterr().err
    assert src.read_bytes() == before


def test_existing_unrelated_output_is_replaced(tmp_path, nearest_model):
    model = nearest_model(scale=2)
    src = make_image(tmp_path / "photo.png")
    old = make_image(tmp_path / "photo_x2.png", color=(1, 2, 3))
    assert main(["upscale", str(src), "-m", str(model)]) == 0
    assert Image.open(old).size == (12, 8)


def test_refuses_batch_where_results_collide(tmp_path, nearest_model, capsys):
    model = nearest_model(scale=2)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    sources = [make_image(tmp_path / d / "same.png") for d in ("a", "b")]
    folder = tmp_path / "out"
    assert main(["upscale", *map(str, sources), "-o", str(folder), "-m", str(model)]) == 2
    assert "overwrite the result of" in capsys.readouterr().err
    assert list(folder.iterdir()) == []


def test_missing_model_explains_how_to_fetch(tmp_path, capsys):
    src = make_image(tmp_path / "a.png")
    assert main(["--models-dir", str(tmp_path), "upscale", str(src)]) == 1
    assert "erivator models fetch general-x4" in capsys.readouterr().err


def test_models_list(tmp_path, capsys):
    (tmp_path / "anime-x4.onnx").write_bytes(b"")
    assert main(["--models-dir", str(tmp_path), "models", "list"]) == 0
    out = capsys.readouterr().out
    assert "general-x4" in out and "(default)" in out
    anime = next(line for line in out.splitlines() if "anime-x4" in line)
    assert "installed" in anime


def test_bench(nearest_model, capsys):
    model = nearest_model(scale=2)
    assert main(["bench", "-m", str(model), "--size", "32", "--runs", "1"]) == 0
    assert "input MP/s" in capsys.readouterr().out
