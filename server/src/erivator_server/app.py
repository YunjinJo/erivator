"""The HTTP API.

    GET    /api/health            liveness (no key needed)
    GET    /api/models            models this server offers
    POST   /api/jobs              upload an image (multipart) and queue it
    GET    /api/jobs/{id}         status and progress
    GET    /api/jobs/{id}/result  the upscaled image, once done
    DELETE /api/jobs/{id}         cancel and delete

There is deliberately no endpoint listing jobs: a job id is a random secret, so without an
API key other people on the network still cannot find someone else's results.
"""

from __future__ import annotations

import hmac
import logging
import secrets
import shutil
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import PurePosixPath

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.security import APIKeyHeader
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from erivator.imageio import FORMATS, normalize_format
from erivator.models import MODELS, ModelSpec, is_installed
from erivator.pipeline import output_size

from . import __version__
from .config import Settings
from .store import ACTIVE, DONE, QUEUED, Job, JobStore
from .worker import JobRunner, Workspace

log = logging.getLogger("erivator_server")

MEDIA_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
MAX_SCALE = 16.0
_WEBP_MAX_SIDE = 16383
_JPEG_MAX_SIDE = 65535
# Room for multipart headers and form fields on top of the file itself.
_FORM_OVERHEAD = 1024 * 1024


class ModelInfo(BaseModel):
    name: str
    scale: int
    description: str
    default: bool


class JobInfo(BaseModel):
    id: str
    status: str
    """queued, running, done, failed or cancelled."""
    model: str
    scale: float
    format: str
    width: int
    height: int
    out_width: int
    out_height: int
    progress: float
    """0 to 1, by tiles processed."""
    tiles_done: int
    tiles_total: int
    queue_position: int | None
    """For queued jobs: how many are ahead (0 = next)."""
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    result_url: str | None


def _time(value: float | None) -> datetime | None:
    return None if value is None else datetime.fromtimestamp(value, UTC)


def _final_scale(job: Job) -> float:
    return job.scale if job.scale is not None else MODELS[job.model].scale


def result_filename(job: Job) -> str:
    stem = PurePosixPath(job.filename.replace("\\", "/")).stem or "image"
    ext = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}[job.format]
    return f"{stem}_x{_final_scale(job):g}.{ext}"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        workspace = Workspace(settings.data_dir)
        store = JobStore(settings.data_dir / "jobs.db")
        runner = JobRunner(settings, store, workspace)
        app.state.workspace, app.state.store, app.state.runner = workspace, store, runner
        offered = [spec.name for spec in available_models()]
        log.info("models offered: %s", ", ".join(offered) or "none (run models fetch)")
        if settings.default_model not in offered:
            log.warning("default model %s is not installed or not enabled", settings.default_model)
        runner.start()
        try:
            yield
        finally:
            runner.stop()
            store.close()

    app = FastAPI(
        title="erivator",
        version=__version__,
        description="Upload an image, get it upscaled. See /docs to try the API.",
        lifespan=lifespan,
    )
    key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def require_key(key: str | None = Depends(key_header)) -> None:
        if settings.api_key and not (key and hmac.compare_digest(key, settings.api_key)):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or wrong X-API-Key")

    def available_models() -> list[ModelSpec]:
        names = settings.enabled_models or tuple(MODELS)
        return [
            MODELS[name]
            for name in names
            if name in MODELS and is_installed(MODELS[name], settings.models_dir)
        ]

    def store(request: Request) -> JobStore:
        return request.app.state.store

    def job_info(job: Job, jobs: JobStore) -> JobInfo:
        if job.status == DONE:
            progress = 1.0
        else:
            progress = job.tiles_done / job.tiles_total if job.tiles_total else 0.0
        return JobInfo(
            id=job.id,
            status=job.status,
            model=job.model,
            scale=_final_scale(job),
            format=job.format.lower(),
            width=job.width,
            height=job.height,
            out_width=job.out_width,
            out_height=job.out_height,
            progress=round(progress, 4),
            tiles_done=job.tiles_done,
            tiles_total=job.tiles_total,
            queue_position=jobs.queue_position(job) if job.status == QUEUED else None,
            error=job.error,
            created_at=_time(job.created_at),
            started_at=_time(job.started_at),
            finished_at=_time(job.finished_at),
            result_url=f"/api/jobs/{job.id}/result" if job.status == DONE else None,
        )

    def get_job(job_id: str, jobs: JobStore) -> Job:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such job")
        return job

    @app.middleware("http")
    async def refuse_oversized_uploads(request: Request, call_next):
        # Checked before the multipart body is read; the file size is checked again after.
        if request.method == "POST" and request.url.path == "/api/jobs":
            length = request.headers.get("content-length", "")
            if length.isdigit() and int(length) > settings.max_upload_bytes + _FORM_OVERHEAD:
                return JSONResponse(
                    {"detail": f"upload is larger than {settings.max_upload_mb:g} MB"},
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                )
        return await call_next(request)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/api/models", dependencies=[Depends(require_key)])
    def list_models() -> list[ModelInfo]:
        return [
            ModelInfo(
                name=spec.name,
                scale=spec.scale,
                description=spec.description,
                default=spec.name == settings.default_model,
            )
            for spec in available_models()
        ]

    @app.post(
        "/api/jobs",
        status_code=status.HTTP_202_ACCEPTED,
        dependencies=[Depends(require_key)],
    )
    def create_job(
        request: Request,
        file: UploadFile = File(..., description="PNG, JPEG, WebP or another image Pillow reads"),
        model: str | None = Form(None, description="model name; default: the server's default"),
        scale: float | None = Form(None, description="final scale; default: the model's"),
        format: str | None = Form(None, description="png, jpeg or webp; default: like the input"),
        quality: int = Form(95, ge=1, le=100, description="JPEG/WebP quality"),
    ) -> JobInfo:
        jobs: JobStore = request.app.state.store
        workspace: Workspace = request.app.state.workspace
        runner: JobRunner = request.app.state.runner

        model = model or settings.default_model
        if model not in {spec.name for spec in available_models()}:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"model '{model}' is not available")
        if scale is not None and not 0 < scale <= MAX_SCALE:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"scale must be in (0, {MAX_SCALE:g}]")
        try:
            out_format = normalize_format(format) if format else None
        except ValueError as e:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e)) from None
        if jobs.count_active() >= settings.max_queue:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "the queue is full; try later")

        job_id = secrets.token_urlsafe(16)
        upload = workspace.upload(job_id)
        try:
            with upload.open("wb") as out:
                shutil.copyfileobj(file.file, out, 1024 * 1024)
            if upload.stat().st_size > settings.max_upload_bytes:
                raise HTTPException(
                    status.HTTP_413_CONTENT_TOO_LARGE,
                    f"upload is larger than {settings.max_upload_mb:g} MB",
                )
            width, height, source_format = _probe(upload, settings)
            spec = MODELS[model]
            final_scale = spec.scale if scale is None else scale
            out_w, out_h = output_size(width, height, final_scale)
            needed = max(width * height * spec.scale**2, out_w * out_h)
            if needed > settings.max_output_pixels:
                raise HTTPException(
                    status.HTTP_413_CONTENT_TOO_LARGE,
                    f"{width}x{height} at {final_scale:g}x needs {needed / 1e6:.0f} MP, over the "
                    f"{settings.max_output_mp:g} MP limit",
                )
            out_format = out_format or (
                source_format if source_format in FORMATS.values() else "PNG"
            )
            side_limit = {"WEBP": _WEBP_MAX_SIDE, "JPEG": _JPEG_MAX_SIDE}.get(out_format)
            if side_limit and max(out_w, out_h) > side_limit:
                raise HTTPException(
                    status.HTTP_400_BAD_REQUEST,
                    f"{out_format} results can be at most {side_limit} pixels per side "
                    f"(this one would be {out_w}x{out_h}); choose png",
                )
            job = Job(
                id=job_id,
                status=QUEUED,
                model=model,
                scale=scale,
                format=out_format,
                quality=quality,
                filename=file.filename or "image",
                width=width,
                height=height,
                out_width=out_w,
                out_height=out_h,
                created_at=time.time(),
            )
            jobs.add(job)
        except BaseException:
            upload.unlink(missing_ok=True)
            raise
        runner.notify()
        return job_info(job, jobs)

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(require_key)])
    def read_job(job_id: str, jobs: JobStore = Depends(store)) -> JobInfo:
        return job_info(get_job(job_id, jobs), jobs)

    @app.get(
        "/api/jobs/{job_id}/result",
        dependencies=[Depends(require_key)],
        response_class=FileResponse,
        responses={200: {"content": {t: {} for t in MEDIA_TYPES.values()}}},
    )
    def read_result(request: Request, job_id: str, jobs: JobStore = Depends(store)):
        job = get_job(job_id, jobs)
        if job.status != DONE:
            raise HTTPException(status.HTTP_409_CONFLICT, f"job is {job.status}, not done")
        path = request.app.state.workspace.result(job)
        if not path.is_file():
            raise HTTPException(status.HTTP_410_GONE, "the result file is gone")
        return FileResponse(path, media_type=MEDIA_TYPES[job.format], filename=result_filename(job))

    @app.delete(
        "/api/jobs/{job_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        dependencies=[Depends(require_key)],
    )
    def delete_job(request: Request, job_id: str, jobs: JobStore = Depends(store)) -> None:
        job = get_job(job_id, jobs)
        if job.status in ACTIVE:
            request.app.state.runner.cancel(job.id)
        jobs.delete(job.id)
        request.app.state.workspace.remove(job)

    return app


def _probe(path, settings: Settings) -> tuple[int, int, str | None]:
    """Width and height after EXIF rotation, and the format, without decoding pixels."""
    try:
        with Image.open(path) as im:
            width, height = im.size
            source_format = im.format
            orientation = _orientation(im)
    except Image.DecompressionBombError:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"image is over the {settings.max_input_mp:g} MP input limit",
        ) from None
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "not an image this server can read"
        ) from None
    if width * height > settings.max_input_pixels:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"{width}x{height} is over the {settings.max_input_mp:g} MP input limit",
        )
    if orientation in (5, 6, 7, 8):
        width, height = height, width
    return width, height, source_format


def _orientation(im: Image.Image) -> int:
    """EXIF orientation from the file header only.

    ``getexif()`` on a PNG decodes the whole image to look for an eXIf chunk after the
    pixel data. Here that would mean decoding every upload twice, so only EXIF found
    before the pixels counts. A rare late eXIf chunk only swaps the reported width and
    height; the pixel-count limits do not depend on rotation, and the result is still
    rotated correctly when the image is processed.
    """
    raw = im.info.get("exif")
    if raw is None:
        if im.format == "PNG":
            return 1
        try:
            return int(im.getexif().get(0x0112, 1))
        except (OSError, ValueError):
            return 1
    exif = Image.Exif()
    try:
        exif.load(raw)
    except (OSError, ValueError, SyntaxError):
        return 1
    return int(exif.get(0x0112, 1))
