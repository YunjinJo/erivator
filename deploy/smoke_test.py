"""Check a running erivator server end to end, using only the standard library.

    python deploy/smoke_test.py http://127.0.0.1:8080 [--api-key KEY]

Waits for /api/health, uploads a generated 32x24 PNG, waits for the job, downloads the
result and checks that it is a PNG of the expected size.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import uuid
import zlib


def make_png(width: int, height: int) -> bytes:
    rows = b"".join(
        b"\0" + bytes(v for x in range(width) for v in (x * 8 % 256, y * 10 % 256, 128))
        for y in range(height)
    )

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def png_size(data: bytes) -> tuple[int, int]:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError("result is not a PNG")
    return struct.unpack(">II", data[16:24])


def request(url: str, key: str | None, data: bytes | None = None, content_type: str | None = None):
    req = urllib.request.Request(url, data=data)
    if key:
        req.add_header("X-API-Key", key)
    if content_type:
        req.add_header("Content-Type", content_type)
    with urllib.request.urlopen(req, timeout=30) as response:
        return response.status, response.read()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("--api-key")
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    deadline = time.monotonic() + args.timeout
    while True:
        try:
            request(f"{base}/api/health", None)
            break
        except (urllib.error.URLError, ConnectionError):
            if time.monotonic() > deadline:
                raise AssertionError("server did not become healthy") from None
            time.sleep(1)

    _, body = request(f"{base}/api/models", args.api_key)
    models = json.loads(body)
    print("models:", ", ".join(m["name"] for m in models))
    model = next(m for m in models if m["default"])

    boundary = uuid.uuid4().hex
    form = (
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="smoke.png"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode()
        + make_png(32, 24)
        + f"\r\n--{boundary}--\r\n".encode()
    )
    status, body = request(
        f"{base}/api/jobs", args.api_key, form, f"multipart/form-data; boundary={boundary}"
    )
    job = json.loads(body)
    print(f"job {job['id']}: {status} {job['status']}")

    while job["status"] in ("queued", "running"):
        if time.monotonic() > deadline:
            raise AssertionError(f"job still {job['status']}")
        time.sleep(0.5)
        job = json.loads(request(f"{base}/api/jobs/{job['id']}", args.api_key)[1])
    if job["status"] != "done":
        raise AssertionError(f"job {job['status']}: {job['error']}")

    _, result = request(f"{base}{job['result_url']}", args.api_key)
    size = png_size(result)
    expected = (32 * model["scale"], 24 * model["scale"])
    if size != expected:
        raise AssertionError(f"result is {size}, expected {expected}")
    print(f"ok: {model['name']} turned 32x24 into {size[0]}x{size[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
