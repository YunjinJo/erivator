"""The ``erivator`` command line tool."""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

from . import __version__
from .models import DEFAULT_MODEL, MODELS, ModelError, fetch, get_spec, is_installed, models_dir


def _scale_label(scale: float) -> str:
    return f"x{scale:g}"


_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _output_path(
    source: Path, output: Path | None, many: bool, scale: float, fmt: str | None
) -> Path:
    """Explicit output file, or ``<stem>_x<scale>.<ext>`` in the output folder (or beside
    the input)."""
    if output is not None and not many and not output.is_dir():
        return output
    folder = output if output is not None else source.parent
    if fmt:
        ext = ".jpg" if fmt == "JPEG" else f".{fmt.lower()}"
    else:
        ext = source.suffix.lower() if source.suffix.lower() in _EXTS else ".png"
    return folder / f"{source.stem}_{_scale_label(scale)}{ext}"


def _path_key(path: Path) -> str:
    return os.path.normcase(str(path.resolve()))


def _file_id(path: Path) -> tuple[int, int] | None:
    """Device and inode of an existing file, so hard links to the same data compare equal."""
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_dev, st.st_ino) if st.st_ino else None


def _identities(path: Path) -> list:
    keys: list = [_path_key(path)]
    file_id = _file_id(path)
    if file_id is not None:
        keys.append(file_id)
    return keys


def _find_conflicts(jobs: list[tuple[Path, Path]]) -> list[str]:
    """Results that would overwrite any input, or each other.

    Checked for the whole batch before anything is written, because an earlier result can
    replace a later input (``photo.png`` then ``photo_x4.png``) before it is read. Paths are
    compared after resolving, and existing files also by identity, which catches hard links.
    """
    inputs: dict = {}
    for source, _ in jobs:
        for key in _identities(source):
            inputs[key] = source
    written: dict = {}
    problems = []
    for source, dest in jobs:
        keys = _identities(dest)
        hit = next((inputs[k] for k in keys if k in inputs), None)
        if hit is not None:
            problems.append(f"{source}: result {dest} would overwrite input {hit}")
            continue
        earlier = next((written[k] for k in keys if k in written), None)
        if earlier is not None:
            problems.append(f"{source}: result {dest} would overwrite the result of {earlier}")
            continue
        for key in keys:
            written[key] = source
    return problems


class _TileReporter:
    def __init__(self, label: str) -> None:
        self.label = label
        self.interactive = sys.stderr.isatty()

    def __call__(self, done: int, total: int) -> None:
        if self.interactive and total > 1:
            print(f"\r{self.label}: tile {done}/{total}", end="", file=sys.stderr, flush=True)

    def finish(self) -> None:
        if self.interactive:
            print("\r\033[K", end="", file=sys.stderr, flush=True)


def cmd_upscale(args: argparse.Namespace) -> int:
    from .engine import Upscaler
    from .imageio import format_for, load_image, normalize_format, save_image
    from .models import resolve_model
    from .pipeline import upscale_image

    inputs = [Path(p) for p in args.inputs]
    many = len(inputs) > 1
    output = Path(args.output) if args.output else None
    if many and output is not None and output.exists() and not output.is_dir():
        print("error: with several inputs, -o must be a folder", file=sys.stderr)
        return 2
    if many and output is not None:
        output.mkdir(parents=True, exist_ok=True)
    fmt = normalize_format(args.format) if args.format else None
    if output is not None and not many and not output.is_dir() and not fmt:
        if format_for(output) is None:
            print(f"error: unknown output type '{output.suffix}'; use --format", file=sys.stderr)
            return 2

    upscaler = Upscaler(
        resolve_model(args.model, args.models_dir), device=args.device, threads=args.threads
    )
    scale = args.scale or upscaler.scale
    max_pixels = int(args.max_output_mp * 1_000_000) if args.max_output_mp else None
    jobs = [(source, _output_path(source, output, many, scale, fmt)) for source in inputs]
    conflicts = _find_conflicts(jobs)
    if conflicts:
        for problem in conflicts:
            print(f"error: {problem}", file=sys.stderr)
        print("nothing was written; choose another -o or --scale", file=sys.stderr)
        return 2

    failures = 0
    for source, dest in jobs:
        reporter = _TileReporter(source.name)
        started = time.perf_counter()
        try:
            image = load_image(source)
            out_fmt = fmt or format_for(dest)
            flatten = out_fmt == "JPEG" and image.alpha is not None
            if flatten:
                print(
                    f"warning: {dest.name}: JPEG has no transparency, using white", file=sys.stderr
                )
            result = upscale_image(
                image,
                upscaler,
                scale=args.scale,
                tile=args.tile,
                tile_pad=args.tile_pad,
                max_output_pixels=max_pixels,
                flatten_onto="white" if flatten else None,
                progress=reporter,
            )
            reporter.finish()
            dest.parent.mkdir(parents=True, exist_ok=True)
            save_image(
                result, dest, fmt=out_fmt, quality=args.quality, icc_profile=image.icc_profile
            )
        except (OSError, ValueError) as e:
            reporter.finish()
            print(f"error: {source}: {e}", file=sys.stderr)
            failures += 1
            continue
        elapsed = time.perf_counter() - started
        w, h = result.size
        print(f"{source} -> {dest} ({w}x{h}, {elapsed:.1f}s)")
    return 1 if failures else 0


def cmd_models_list(args: argparse.Namespace) -> int:
    folder = models_dir(args.models_dir)
    print(f"models folder: {folder}")
    for spec in MODELS.values():
        mark = "installed" if is_installed(spec, folder) else "-"
        default = " (default)" if spec.name == DEFAULT_MODEL else ""
        print(f"  {spec.name:<12} x{spec.scale}  {mark:<9}  {spec.description}{default}")
    return 0


def cmd_models_fetch(args: argparse.Namespace) -> int:
    names = list(MODELS) if args.names == ["all"] else args.names
    specs = [get_spec(name) for name in names]
    if args.source and len(specs) != 1:
        print("error: --source works with one model at a time", file=sys.stderr)
        return 2
    interactive = sys.stderr.isatty()
    for spec in specs:

        def progress(done: int, total: int, name: str = spec.name) -> None:
            if interactive and total:
                print(f"\r{name}: downloading {done / total:.0%}", end="", file=sys.stderr)

        if args.force or not is_installed(spec, args.models_dir):
            print(f"{spec.name}: preparing ({spec.size_bytes / 1e6:.0f} MB)", file=sys.stderr)
        path = fetch(spec, args.models_dir, source=args.source, force=args.force, progress=progress)
        if interactive:
            print("\r\033[K", end="", file=sys.stderr)
        print(f"{spec.name}: {path}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    import numpy as np

    from .engine import Upscaler
    from .models import resolve_model

    upscaler = Upscaler(
        resolve_model(args.model, args.models_dir), device=args.device, threads=args.threads
    )
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0 : args.size, 0 : args.size]
    base = np.stack([xx, yy, (xx + yy) / 2], axis=2) * (255.0 / max(args.size, 1))
    image = np.clip(base + rng.normal(0, 12, base.shape), 0, 255).astype(np.uint8)
    tile = upscaler.default_tile if args.tile is None else args.tile
    pad = upscaler.default_tile_pad if args.tile_pad is None else args.tile_pad

    upscaler.upscale(image[:32, :32], tile=0)  # warm up
    times = []
    for _ in range(args.runs):
        started = time.perf_counter()
        upscaler.upscale(image, tile=tile, tile_pad=pad)
        times.append(time.perf_counter() - started)
    median = statistics.median(times)
    megapixels = args.size * args.size / 1e6
    print(f"model      {upscaler.name} (x{upscaler.scale})")
    print(f"providers  {', '.join(upscaler.providers)}")
    print(f"threads    {args.threads or 'default'}")
    size = f"{args.size}x{args.size} ({megapixels:.2f} MP)"
    print(f"input      {size}, tile {tile}, pad {pad}")
    print(f"time       median {median:.2f}s over {args.runs} run(s)")
    print(f"speed      {megapixels / median:.3f} input MP/s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    from .engine import DEVICES
    from .pipeline import DEFAULT_MAX_OUTPUT_PIXELS

    parser = argparse.ArgumentParser(prog="erivator", description="AI image upscaling")
    parser.add_argument("--version", action="version", version=f"erivator {__version__}")
    parser.add_argument(
        "--models-dir", help="folder with the ONNX models (default: ERIVATOR_MODELS_DIR or cache)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_runtime_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("-m", "--model", default=DEFAULT_MODEL, help="model name or .onnx file path")
        p.add_argument("--device", default="cpu", choices=DEVICES)
        p.add_argument("--threads", type=int, help="CPU threads (default: all cores)")
        p.add_argument(
            "--tile", type=int, help="tile size in input pixels, 0 = no tiling (default: model's)"
        )
        p.add_argument(
            "--tile-pad", type=int, help="context pixels around each tile (default: model's)"
        )

    up = sub.add_parser("upscale", help="upscale images")
    up.add_argument("inputs", nargs="+", help="image files")
    up.add_argument(
        "-o", "--output", help="output file, or folder for several inputs (default: next to input)"
    )
    up.add_argument("-s", "--scale", type=float, help="final scale (default: the model's)")
    up.add_argument("-f", "--format", help="png, jpeg, or webp (default: from the file name)")
    up.add_argument("-q", "--quality", type=int, default=95, help="JPEG/WebP quality")
    up.add_argument(
        "--max-output-mp",
        type=float,
        default=DEFAULT_MAX_OUTPUT_PIXELS / 1e6,
        help="refuse results larger than this many megapixels (0 = no limit)",
    )
    add_runtime_options(up)
    up.set_defaults(func=cmd_upscale)

    models = sub.add_parser("models", help="list or download models")
    models_sub = models.add_subparsers(dest="models_command", required=True)
    ls = models_sub.add_parser("list", help="show built-in models")
    ls.set_defaults(func=cmd_models_list)
    fe = models_sub.add_parser("fetch", help="download and convert models to ONNX")
    fe.add_argument("names", nargs="+", help="model names, or 'all'")
    fe.add_argument("--source", help="convert this local .pth file instead of downloading")
    fe.add_argument("--force", action="store_true", help="convert again even if installed")
    fe.set_defaults(func=cmd_models_fetch)

    bench = sub.add_parser("bench", help="measure upscaling speed on a synthetic image")
    bench.add_argument("--size", type=int, default=512, help="square input size in pixels")
    bench.add_argument("--runs", type=int, default=3)
    add_runtime_options(bench)
    bench.set_defaults(func=cmd_bench)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ModelError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
