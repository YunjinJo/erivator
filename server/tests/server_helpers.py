"""Helpers shared by the server tests (imported by name; see pythonpath in pyproject)."""

from __future__ import annotations

import io
import time

from PIL import Image


def image_bytes(size=(8, 6), mode="RGB", color=(10, 200, 30), fmt="PNG", **params) -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format=fmt, **params)
    return buf.getvalue()


def submit(client, data: bytes, filename="photo.png", headers=None, **fields):
    form = {k: str(v) for k, v in fields.items()}
    return client.post(
        "/api/jobs", files={"file": (filename, data)}, data=form, headers=headers or {}
    )


def wait_for(client, job_id: str, headers=None, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        info = client.get(f"/api/jobs/{job_id}", headers=headers or {}).json()
        if info["status"] not in ("queued", "running"):
            return info
        if time.monotonic() > deadline:
            raise AssertionError(f"job still {info['status']} after {timeout}s")
        time.sleep(0.05)
