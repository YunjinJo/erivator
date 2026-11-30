"""Server settings, read from ``ERIVATOR_*`` environment variables."""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from erivator.models import DEFAULT_MODEL


def _default_data_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "erivator" / "server"
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "erivator" / "server"


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    """Uploads, results and the job database. ``/data`` in the container."""
    models_dir: Path | None = None
    """Folder with the ONNX models; None uses erivator-core's default."""
    host: str = "0.0.0.0"
    port: int = 8080
    api_key: str | None = None
    """When set, every /api request except /api/health needs this key."""
    default_model: str = DEFAULT_MODEL
    enabled_models: tuple[str, ...] | None = None
    """Models offered to clients; None offers every installed built-in model."""
    workers: int = 1
    """Images processed at the same time. Each needs its own memory for the model."""
    threads: int = 0
    """CPU threads per image; 0 lets ONNX Runtime use all cores."""
    max_upload_mb: float = 50
    max_input_mp: float = 50
    max_output_mp: float = 200
    max_queue: int = 20
    """Jobs waiting or running at once; more are refused until some finish."""
    result_ttl_hours: float = 24
    """Finished jobs and their files are deleted after this long."""

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def max_input_pixels(self) -> int:
        return int(self.max_input_mp * 1_000_000)

    @property
    def max_output_pixels(self) -> int:
        return int(self.max_output_mp * 1_000_000)

    @property
    def result_ttl_seconds(self) -> float:
        return self.result_ttl_hours * 3600

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env

        def get(name: str) -> str | None:
            value = env.get(f"ERIVATOR_{name}", "").strip()
            return value or None

        def number(name: str, default, kind=float):
            raw = get(name)
            if raw is None:
                return default
            try:
                value = kind(raw)
            except ValueError:
                raise ValueError(f"ERIVATOR_{name} must be a number, got '{raw}'") from None
            if not math.isfinite(value):  # float() accepts "inf" and "nan"
                raise ValueError(f"ERIVATOR_{name} must be a finite number, got '{raw}'")
            if value < 0:
                raise ValueError(f"ERIVATOR_{name} must not be negative")
            return value

        enabled = get("ENABLED_MODELS")
        models_dir = get("MODELS_DIR")
        settings = cls(
            data_dir=Path(get("DATA_DIR") or _default_data_dir()),
            models_dir=Path(models_dir) if models_dir else None,
            host=get("HOST") or cls.host,
            port=number("PORT", cls.port, int),
            api_key=get("API_KEY"),
            default_model=get("DEFAULT_MODEL") or cls.default_model,
            enabled_models=tuple(m.strip() for m in enabled.split(",") if m.strip())
            if enabled
            else None,
            workers=number("WORKERS", cls.workers, int),
            threads=number("THREADS", cls.threads, int),
            max_upload_mb=number("MAX_UPLOAD_MB", cls.max_upload_mb),
            max_input_mp=number("MAX_INPUT_MP", cls.max_input_mp),
            max_output_mp=number("MAX_OUTPUT_MP", cls.max_output_mp),
            max_queue=number("MAX_QUEUE", cls.max_queue, int),
            result_ttl_hours=number("RESULT_TTL_HOURS", cls.result_ttl_hours),
        )
        if settings.workers < 1:
            raise ValueError("ERIVATOR_WORKERS must be at least 1")
        return settings
