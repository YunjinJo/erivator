"""Built-in model list, model folder, and downloading/converting models.

Models are stored as ONNX files named ``<name>.onnx`` in the models folder. The original
PyTorch weights are kept next to them in ``sources/`` so a model can be re-converted
without downloading it again.
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__

_REALESRGAN = "https://github.com/xinntao/Real-ESRGAN/releases/download"

# Called with (bytes_done, bytes_total) while downloading; bytes_total is 0 if unknown.
DownloadProgress = Callable[[int, int], None]


class ModelError(Exception):
    """A model is unknown, missing, or failed verification."""


@dataclass(frozen=True, eq=False)
class ModelSpec:
    name: str
    description: str
    scale: int
    arch: str
    arch_params: dict = field(repr=False)
    url: str
    sha256: str
    size_bytes: int
    # Default tile size (input pixels). Larger networks need smaller tiles to fit in memory.
    tile: int
    # Default context around each tile (input pixels). Networks that look further need
    # more, or the tile borders show; measured per model by comparing against no tiling.
    tile_pad: int
    license: str = "BSD-3-Clause"
    # The input height and width must be a multiple of this (pixel-unshuffle models).
    multiple_of: int = 1

    @property
    def filename(self) -> str:
        return f"{self.name}.onnx"

    @property
    def source_filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


MODELS: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in [
        ModelSpec(
            name="general-x4",
            description="Small and fast, for general photos (realesr-general-x4v3)",
            scale=4,
            arch="srvgg",
            arch_params={"num_feat": 64, "num_conv": 32, "upscale": 4},
            url=f"{_REALESRGAN}/v0.2.5.0/realesr-general-x4v3.pth",
            sha256="8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
            size_bytes=4885111,
            tile=512,
            tile_pad=16,
        ),
        ModelSpec(
            name="photo-x4",
            description="Higher quality, much slower (RealESRGAN_x4plus)",
            scale=4,
            arch="rrdb",
            arch_params={"scale": 4, "num_feat": 64, "num_block": 23, "num_grow_ch": 32},
            url=f"{_REALESRGAN}/v0.1.0/RealESRGAN_x4plus.pth",
            sha256="4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
            size_bytes=67040989,
            tile=256,
            tile_pad=48,
        ),
        ModelSpec(
            name="photo-x2",
            description="2x upscaling, slow (RealESRGAN_x2plus)",
            scale=2,
            arch="rrdb",
            arch_params={"scale": 2, "num_feat": 64, "num_block": 23, "num_grow_ch": 32},
            url=f"{_REALESRGAN}/v0.2.1/RealESRGAN_x2plus.pth",
            sha256="49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
            size_bytes=67061725,
            tile=512,
            tile_pad=96,
            multiple_of=2,
        ),
        ModelSpec(
            name="anime-x4",
            description="Illustrations and anime (RealESRGAN_x4plus_anime_6B)",
            scale=4,
            arch="rrdb",
            arch_params={"scale": 4, "num_feat": 64, "num_block": 6, "num_grow_ch": 32},
            url=f"{_REALESRGAN}/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
            sha256="f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da",
            size_bytes=17938799,
            tile=256,
            tile_pad=48,
        ),
    ]
}

DEFAULT_MODEL = "general-x4"


def models_dir(override: str | os.PathLike | None = None) -> Path:
    """Folder holding the ONNX models.

    Order: explicit ``override``, ``ERIVATOR_MODELS_DIR``, then the per-user cache folder.
    """
    if override:
        return Path(override)
    env = os.environ.get("ERIVATOR_MODELS_DIR")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "erivator" / "models"
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "erivator" / "models"


def get_spec(name: str) -> ModelSpec:
    try:
        return MODELS[name]
    except KeyError:
        known = ", ".join(MODELS)
        raise ModelError(f"unknown model '{name}' (known models: {known})") from None


def resolve_model(name_or_path: str, directory: str | os.PathLike | None = None) -> Path:
    """Turn a model name or a path to an ``.onnx`` file into an existing file path."""
    if name_or_path.lower().endswith(".onnx"):
        path = Path(name_or_path)
        if not path.is_file():
            raise ModelError(f"model file not found: {path}")
        return path
    spec = get_spec(name_or_path)
    path = models_dir(directory) / spec.filename
    if not path.is_file():
        raise ModelError(
            f"model '{spec.name}' is not installed in {path.parent}. "
            f"Run: erivator models fetch {spec.name}"
        )
    return path


def is_installed(spec: ModelSpec, directory: str | os.PathLike | None = None) -> bool:
    return (models_dir(directory) / spec.filename).is_file()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify(spec: ModelSpec, path: Path) -> None:
    actual = sha256_file(path)
    if actual != spec.sha256:
        raise ModelError(f"checksum mismatch for {path.name}: expected {spec.sha256}, got {actual}")


def download_source(
    spec: ModelSpec,
    directory: str | os.PathLike | None = None,
    progress: DownloadProgress | None = None,
) -> Path:
    """Download the original weights into ``<models>/sources`` and verify the checksum."""
    dest = models_dir(directory) / "sources" / spec.source_filename
    if dest.is_file():
        try:
            _verify(spec, dest)
            return dest
        except ModelError:
            dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(spec.url, headers={"User-Agent": f"erivator/{__version__}"})
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(request, timeout=60) as response, tmp.open("wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            for chunk in iter(lambda: response.read(1 << 16), b""):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
        if digest.hexdigest() != spec.sha256:
            raise ModelError(
                f"checksum mismatch for {spec.source_filename}: "
                f"expected {spec.sha256}, got {digest.hexdigest()}"
            )
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def fetch(
    spec: ModelSpec,
    directory: str | os.PathLike | None = None,
    *,
    source: str | os.PathLike | None = None,
    force: bool = False,
    progress: DownloadProgress | None = None,
) -> Path:
    """Make sure ``spec`` is installed as ONNX, downloading and converting it if needed.

    ``source`` is an already-downloaded ``.pth`` file to convert instead of downloading;
    its checksum is still verified.
    """
    dest = models_dir(directory) / spec.filename
    if dest.is_file() and not force:
        return dest
    if source:
        weights = Path(source)
        _verify(spec, weights)
    else:
        weights = download_source(spec, directory, progress)

    from .convert import convert  # needs the optional "convert" dependencies

    dest.parent.mkdir(parents=True, exist_ok=True)
    convert(spec, weights, dest)
    return dest
