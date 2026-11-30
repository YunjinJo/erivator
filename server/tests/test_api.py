import asyncio
import io
import threading
import time
import zlib

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from server_helpers import image_bytes, submit, wait_for

from erivator_server import app as app_module
from erivator_server import worker
from erivator_server.app import Admission, QueueFull, create_app


def test_health_needs_no_key(make_client):
    client = make_client(api_key="secret")
    assert client.get("/api/health").json()["status"] == "ok"


def test_models_lists_installed_and_enabled(client, make_client):
    models = {m["name"]: m for m in client.get("/api/models").json()}
    assert set(models) == {"general-x4", "anime-x4"}
    assert models["general-x4"]["default"] and models["general-x4"]["scale"] == 4

    limited = make_client(enabled_models=("anime-x4", "photo-x4"))
    assert [m["name"] for m in limited.get("/api/models").json()] == ["anime-x4"]


def test_upload_process_and_download(client):
    response = submit(client, image_bytes((8, 6)), filename="C:\\fakepath\\photo.png")
    assert response.status_code == 202
    job = response.json()
    assert job["status"] in ("queued", "running", "done")
    assert (job["model"], job["width"], job["out_width"], job["out_height"]) == (
        "general-x4",
        8,
        32,
        24,
    )

    done = wait_for(client, job["id"])
    assert done["status"] == "done" and done["progress"] == 1.0
    assert done["result_url"] == f"/api/jobs/{job['id']}/result"

    result = client.get(done["result_url"])
    assert result.status_code == 200
    assert result.headers["content-type"] == "image/png"
    assert 'filename="photo_x4.png"' in result.headers["content-disposition"]
    image = Image.open(io.BytesIO(result.content))
    assert image.size == (32, 24) and image.getpixel((31, 23)) == (10, 200, 30)


def test_format_scale_and_model_options(client):
    job = submit(
        client, image_bytes((8, 6)), model="anime-x4", scale=2, format="jpeg", quality=80
    ).json()
    assert (job["model"], job["scale"], job["format"]) == ("anime-x4", 2.0, "jpeg")
    done = wait_for(client, job["id"])
    result = client.get(done["result_url"])
    assert result.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(result.content)).size == (16, 12)


def test_exif_rotation_is_reflected_in_sizes(client):
    exif = Image.Exif()
    exif[0x0112] = 6
    data = image_bytes((20, 10), fmt="JPEG", exif=exif.tobytes())
    job = submit(client, data, filename="rotated.jpg").json()
    assert (job["width"], job["height"], job["format"]) == (10, 20, "jpeg")
    done = wait_for(client, job["id"])
    assert Image.open(io.BytesIO(client.get(done["result_url"]).content)).size == (40, 80)

    # Pillow writes a PNG's eXIf chunk before the pixel data, where the probe reads it.
    png = image_bytes((20, 10), exif=exif.tobytes())
    job = submit(client, png, filename="rotated.png").json()
    assert (job["width"], job["height"], job["format"]) == (10, 20, "png")


def test_rejects_bad_requests(client):
    png = image_bytes()
    assert submit(client, b"not an image").status_code == 400
    assert submit(client, png, model="photo-x4").status_code == 400  # not installed
    assert submit(client, png, scale=0).status_code == 400
    assert submit(client, png, scale=99).status_code == 400
    assert submit(client, png, format="tiff").status_code == 400
    assert submit(client, png, quality=0).status_code == 422


def test_size_limits(make_client):
    small = make_client(max_input_mp=0.0001, max_output_mp=0.001, max_upload_mb=0.01)
    assert submit(small, image_bytes((20, 10))).status_code == 413  # 200 px > 100 px input
    response = submit(small, image_bytes((10, 5)))  # 50 px in, 800 px out: fits
    assert response.status_code == 202
    assert submit(small, image_bytes((10, 9))).status_code == 413  # 1440 px out > 1000
    big_upload = image_bytes((10, 5)) + b"\0" * 20_000  # file is over 10 KB
    assert submit(small, big_upload).status_code == 413


def test_upload_too_large_is_refused_before_reading(make_client):
    client = make_client(max_upload_mb=0.001)
    response = client.post(
        "/api/jobs",
        content=b"x" * 2_000_000,
        headers={"content-type": "multipart/form-data; boundary=x"},
    )
    assert response.status_code == 413


def test_chunked_upload_without_length_is_cut_off(make_client, tmp_path):
    client = make_client(max_upload_mb=0.001)  # 1 KB file, plus 1 MB for the form itself

    def body():
        yield b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\n\r\n'
        for _ in range(64):  # 4 MB in 64 KB chunks, sent without a Content-Length
            yield b"\0" * 65536

    response = client.post(
        "/api/jobs", content=body(), headers={"content-type": "multipart/form-data; boundary=x"}
    )
    assert response.status_code == 413
    assert list((tmp_path / "data" / "uploads").iterdir()) == []


def stream_upload(
    client, headers=(), chunks: int = 64, root_path: str = "", path: str | None = None
) -> tuple[int, int]:
    """POST a 4 MB chunked upload straight into the ASGI app; returns (status, chunks read).

    The test client buffers the whole body before calling the app, which would hide
    whether the server stops reading early, so this drives the app directly. ``client``
    must be entered, so the app's startup has run.
    """
    head = b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\n\r\n'
    read = 0
    messages = []

    async def receive():
        nonlocal read
        read += 1
        body = head if read == 1 else b"\0" * 65536
        return {"type": "http.request", "body": body, "more_body": read <= chunks}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path if path is not None else root_path + "/api/jobs",
        "raw_path": (path if path is not None else root_path + "/api/jobs").encode(),
        "query_string": b"",
        "root_path": root_path,
        "headers": [(b"content-type", b"multipart/form-data; boundary=x"), *headers],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 80),
    }
    asyncio.run(client.app(scope, receive, send))
    start = next(m for m in messages if m["type"] == "http.response.start")
    return start["status"], read


def test_chunked_upload_is_refused_while_streaming(make_client):
    status, read = stream_upload(make_client(max_upload_mb=0.001))
    assert status == 413
    assert read < 20  # stopped a little past the 1 MB limit, not after all 4 MB


def test_refused_uploads_are_not_read_at_all(make_client):
    # Wrong key, or a full queue: answered before a single body byte is read.
    assert stream_upload(make_client(api_key="secret")) == (401, 0)
    assert stream_upload(make_client(api_key="secret"), [(b"x-api-key", b"nope")]) == (401, 0)
    assert stream_upload(make_client(max_queue=0)) == (429, 0)


def test_upload_under_a_url_prefix(make_settings, make_client):
    # Behind a reverse proxy path or `uvicorn --root-path`, the gate still applies...
    assert stream_upload(make_client(max_queue=0), root_path="/erivator") == (429, 0)
    # ...also when the proxy already stripped the prefix: root_path "/a", path "/api/jobs"
    # (which starts with "/a" but not at a segment boundary) is still the upload route.
    full = make_client(max_queue=0)
    assert stream_upload(full, root_path="/a", path="/api/jobs") == (429, 0)
    # ...and a normal upload still gets its queue place handed over.
    with TestClient(create_app(make_settings()), root_path="/erivator") as client:
        response = client.post("/erivator/api/jobs", files={"file": ("a.png", image_bytes())})
        assert response.status_code == 202
        job_id = response.json()["id"]
        done = client.get(f"/erivator/api/jobs/{job_id}").json()
        while done["status"] in ("queued", "running"):
            time.sleep(0.05)
            done = client.get(f"/erivator/api/jobs/{job_id}").json()
        # Links handed back include the prefix, so clients can follow them as given.
        assert done["result_url"] == f"/erivator/api/jobs/{job_id}/result"
        assert client.get(done["result_url"]).status_code == 200
        root = client.get("/erivator/", follow_redirects=False)
        assert root.headers["location"] == "/erivator/docs"


def test_rotation_found_only_after_the_pixels_corrects_the_sizes(client):
    # A PNG whose eXIf chunk comes after the image data: the upload probe (header only)
    # sees no rotation, the worker does, and the job ends up with the real sizes.
    exif = Image.Exif()
    exif[0x0112] = 6
    payload = exif.tobytes()[6:]  # the chunk holds the TIFF data without "Exif\0\0"
    png = image_bytes((20, 10))
    chunk = len(payload).to_bytes(4, "big") + b"eXIf" + payload
    chunk += zlib.crc32(b"eXIf" + payload).to_bytes(4, "big")
    late = png[:-12] + chunk + png[-12:]  # just before IEND
    job = submit(client, late, filename="late.png").json()
    assert (job["width"], job["height"]) == (20, 10)
    done = wait_for(client, job["id"])
    assert (done["width"], done["height"], done["out_width"], done["out_height"]) == (
        10,
        20,
        40,
        80,
    )
    image = Image.open(io.BytesIO(client.get(done["result_url"]).content))
    assert image.size == (40, 80)


def test_malformed_exif_orientation_is_ignored(client):
    # Orientation stored as the text "sideways" (Pillow refuses to write that itself):
    # big-endian TIFF header, one IFD entry (tag 0x0112, type ASCII, 9 bytes at offset 26).
    text = (
        b"Exif\0\0MM\0\x2a\0\0\0\x08"
        + b"\0\x01"
        + b"\x01\x12\0\x02\0\0\0\x09\0\0\0\x1a"
        + b"\0\0\0\0"
        + b"sideways\0"
    )
    out_of_range = Image.Exif()
    out_of_range[0x0112] = 9
    for exif in (text, out_of_range.tobytes()):
        response = submit(client, image_bytes((20, 10), fmt="JPEG", exif=exif), filename="o.jpg")
        assert response.status_code == 202
        job = response.json()
        assert (job["width"], job["height"]) == (20, 10)
        assert wait_for(client, job["id"])["status"] == "done"


def test_queue_limit_holds_for_concurrent_uploads(make_client, monkeypatch):
    client = make_client(max_queue=1)
    real_probe = app_module._probe
    probing = threading.Event()

    def slow_probe(*args, **kwargs):
        probing.set()
        time.sleep(0.5)
        return real_probe(*args, **kwargs)

    monkeypatch.setattr(app_module, "_probe", slow_probe)
    codes = {}
    first = threading.Thread(target=lambda: codes.update(first=submit(client, image_bytes())))
    first.start()
    assert probing.wait(5)
    codes["second"] = submit(client, image_bytes())  # the first is still being checked
    first.join(10)
    assert (codes["first"].status_code, codes["second"].status_code) == (202, 429)


def test_admission_reservations():
    active = [0]
    admission = Admission(1, lambda: active[0])
    first = admission.reserve()
    with pytest.raises(QueueFull):
        admission.reserve()
    first.release()
    first.release()  # releasing twice gives back only one place
    second = admission.reserve()
    second.admit(lambda: active.__setitem__(0, 1))  # the place is now the queued job
    second.release()  # no effect after admit
    with pytest.raises(QueueFull):
        admission.reserve()
    active[0] = 0
    admission.reserve()


def test_jpeg_side_limit_is_the_encoders(client):
    # 16376 px at 4x is 65504: under 65535 but over libjpeg's real 65500 limit.
    response = submit(client, image_bytes((16376, 1)), format="jpeg")
    assert response.status_code == 400 and "65500" in response.json()["detail"]
    assert submit(client, image_bytes((16375, 1)), format="jpeg").status_code == 202


def test_missing_result_file_is_gone_not_an_error(client, tmp_path):
    job = submit(client, image_bytes()).json()
    wait_for(client, job["id"])
    for path in (tmp_path / "data" / "results").iterdir():
        path.unlink()
    assert client.get(f"/api/jobs/{job['id']}/result").status_code == 410


def test_non_ascii_api_key(make_client):
    key = "비밀-키"
    client = make_client(api_key=key)
    assert client.get("/api/models", headers={"X-API-Key": key.encode()}).status_code == 200
    assert client.get("/api/models", headers={"X-API-Key": "다른".encode()}).status_code == 401
    assert submit(client, image_bytes(), headers={"X-API-Key": key.encode()}).status_code == 202
    ascii_client = make_client(api_key="secret")
    response = ascii_client.get("/api/models", headers={"X-API-Key": key.encode()})
    assert response.status_code == 401


def test_deleting_a_running_job(client, tmp_path, monkeypatch):
    saving, release = threading.Event(), threading.Event()
    real_save = worker.save_image

    def slow_save(*args, **kwargs):
        saving.set()
        release.wait(10)
        return real_save(*args, **kwargs)

    monkeypatch.setattr(worker, "save_image", slow_save)
    job = submit(client, image_bytes()).json()
    assert saving.wait(10)
    assert client.delete(f"/api/jobs/{job['id']}").status_code == 204
    release.set()
    data = tmp_path / "data"
    deadline = time.monotonic() + 10
    while any(list((data / d).iterdir()) for d in ("uploads", "results")):
        assert time.monotonic() < deadline, "worker left files behind"
        time.sleep(0.05)
    assert client.get(f"/api/jobs/{job['id']}").status_code == 404


def test_webp_side_limit_is_checked_up_front(client):
    response = submit(client, image_bytes((5000, 1)), format="webp")
    assert response.status_code == 400 and "16383" in response.json()["detail"]


def test_api_key(make_client):
    client = make_client(api_key="secret")
    assert client.get("/api/models").status_code == 401
    assert client.get("/api/models", headers={"X-API-Key": "wrong"}).status_code == 401
    headers = {"X-API-Key": "secret"}
    assert client.get("/api/models", headers=headers).status_code == 200
    assert submit(client, image_bytes()).status_code == 401
    job = submit(client, image_bytes(), headers=headers).json()
    assert wait_for(client, job["id"], headers=headers)["status"] == "done"
    assert client.get(f"/api/jobs/{job['id']}/result").status_code == 401


def test_failed_job_reports_error_and_has_no_result(client):
    # Noise does not compress, so cutting the end leaves a readable header and broken pixels.
    noise = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(noise).save(buf, format="PNG")
    truncated = buf.getvalue()[:-2000]
    job = submit(client, truncated).json()
    done = wait_for(client, job["id"])
    assert done["status"] == "failed" and done["error"]
    assert client.get(f"/api/jobs/{job['id']}/result").status_code == 409


def test_delete_removes_job_and_files(client, tmp_path):
    job = submit(client, image_bytes()).json()
    wait_for(client, job["id"])
    assert client.delete(f"/api/jobs/{job['id']}").status_code == 204
    assert client.get(f"/api/jobs/{job['id']}").status_code == 404
    assert client.delete(f"/api/jobs/{job['id']}").status_code == 404
    assert list((tmp_path / "data" / "results").iterdir()) == []


def test_full_queue_is_refused(make_client):
    assert submit(make_client(max_queue=0), image_bytes()).status_code == 429


def test_unknown_job(client):
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/jobs/nope/result").status_code == 404


def test_root_points_to_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307) and response.headers["location"] == "/docs"
