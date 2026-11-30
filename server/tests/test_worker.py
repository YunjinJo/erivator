"""Job store and runner, without HTTP."""

import os
import sqlite3
import threading
import time

from server_helpers import image_bytes

from erivator_server import worker
from erivator_server.store import (
    CANCELLED,
    DONE,
    FAILED,
    MAX_ATTEMPTS,
    QUEUED,
    RUNNING,
    Job,
    JobStore,
)
from erivator_server.worker import JobRunner, Workspace


def make_job(job_id: str, created_at: float, **fields) -> Job:
    values = dict(
        id=job_id,
        status=QUEUED,
        model="general-x4",
        scale=None,
        format="PNG",
        quality=95,
        filename="a.png",
        width=8,
        height=6,
        out_width=32,
        out_height=24,
        created_at=created_at,
    )
    values.update(fields)
    return Job(**values)


def setup(make_settings, **overrides):
    settings = make_settings(**overrides)
    store = JobStore(settings.data_dir / "jobs.db")
    workspace = Workspace(settings.data_dir)
    return settings, store, workspace, JobRunner(settings, store, workspace)


def add_with_upload(store, workspace, job: Job, size=(8, 6)) -> None:
    workspace.upload(job.id).write_bytes(image_bytes(size))
    store.add(job)


def test_store_claims_oldest_first_and_finishes_once(make_settings):
    _, store, _, _ = setup(make_settings)
    store.add(make_job("b", 2.0))
    store.add(make_job("a", 1.0))
    assert store.queue_position(store.get("b")) == 1
    assert store.claim_next().id == "a"
    assert store.get("a").status == RUNNING
    assert store.finish("a", DONE) and not store.finish("a", CANCELLED)
    assert store.claim_next().id == "b" and store.claim_next() is None


def test_running_jobs_are_requeued_after_restart(make_settings):
    _, store, _, _ = setup(make_settings)
    store.add(make_job("a", 1.0))
    store.claim_next()
    assert store.requeue_running() == (1, 0)
    assert store.get("a").status == QUEUED


def test_job_that_keeps_killing_the_server_is_failed(make_settings):
    _, store, _, _ = setup(make_settings)
    store.add(make_job("a", 1.0))
    for _ in range(MAX_ATTEMPTS - 1):  # the process dies while running it, then restarts
        store.claim_next()
        assert store.requeue_running() == (1, 0)
    store.claim_next()
    assert store.requeue_running() == (0, 1)
    job = store.get("a")
    assert job.status == FAILED and "out of memory" in job.error


def test_clean_stop_does_not_count_as_an_attempt(make_settings):
    _, store, _, _ = setup(make_settings)
    store.add(make_job("a", 1.0))
    for _ in range(MAX_ATTEMPTS + 2):
        store.claim_next()
        assert store.unclaim("a")
    assert store.get("a").attempts == 0 and store.get("a").status == QUEUED


def test_old_database_gets_new_columns(make_settings):
    settings = make_settings()
    settings.data_dir.mkdir(parents=True)
    old = sqlite3.connect(settings.data_dir / "jobs.db")
    old.execute(
        "CREATE TABLE jobs (id TEXT PRIMARY KEY, status TEXT NOT NULL, model TEXT NOT NULL, "
        "scale REAL, format TEXT NOT NULL, quality INTEGER NOT NULL, filename TEXT NOT NULL, "
        "width INTEGER NOT NULL, height INTEGER NOT NULL, out_width INTEGER NOT NULL, "
        "out_height INTEGER NOT NULL, tiles_done INTEGER NOT NULL DEFAULT 0, "
        "tiles_total INTEGER NOT NULL DEFAULT 0, error TEXT, created_at REAL NOT NULL, "
        "started_at REAL, finished_at REAL)"
    )
    old.execute(
        "INSERT INTO jobs (id, status, model, format, quality, filename, width, height, "
        "out_width, out_height, created_at) VALUES ('a', 'queued', 'general-x4', 'PNG', 95, "
        "'a.png', 8, 6, 32, 24, 1.0)"
    )
    old.commit()
    old.close()
    store = JobStore(settings.data_dir / "jobs.db")
    assert store.get("a").attempts == 0
    assert store.claim_next().attempts == 1


def test_stop_waits_for_a_job_that_is_saving(make_settings, monkeypatch):
    _, store, workspace, runner = setup(make_settings)
    saving, release = threading.Event(), threading.Event()
    real_save = worker.save_image

    def slow_save(*args, **kwargs):
        saving.set()
        release.wait(10)
        return real_save(*args, **kwargs)

    monkeypatch.setattr(worker, "save_image", slow_save)
    add_with_upload(store, workspace, make_job("a", 1.0))
    runner.start()
    runner.notify()
    assert saving.wait(10)
    stopper = threading.Thread(target=runner.stop)
    stopper.start()
    stopper.join(0.3)
    assert stopper.is_alive()  # still waiting for the worker
    release.set()
    stopper.join(10)
    assert not stopper.is_alive()
    # Past its last tile when asked to stop, so it finished; the store is still usable.
    assert store.get("a").status == DONE
    assert workspace.result(store.get("a")).is_file()


def test_runner_processes_a_job(make_settings):
    _, store, workspace, runner = setup(make_settings)
    add_with_upload(store, workspace, make_job("a", 1.0), size=(40, 20))
    runner.run(store.claim_next())
    job = store.get("a")
    assert job.status == DONE and job.tiles_done == job.tiles_total > 1
    assert workspace.result(job).is_file()
    assert not workspace.upload("a").exists()


def test_cancel_stops_a_running_job(make_settings):
    _, store, workspace, runner = setup(make_settings)
    add_with_upload(store, workspace, make_job("a", 1.0), size=(40, 20))
    runner.cancel("a")
    job = store.claim_next()
    runner.run(job)
    assert store.get("a").status == CANCELLED
    assert not workspace.result(job).exists() and not workspace.upload("a").exists()


def test_shutdown_puts_the_job_back_in_the_queue(make_settings):
    _, store, workspace, runner = setup(make_settings)
    add_with_upload(store, workspace, make_job("a", 1.0))
    runner._stop.set()
    runner.run(store.claim_next())
    job = store.get("a")
    assert (job.status, job.attempts) == (QUEUED, 0)
    assert workspace.upload("a").exists()


def test_worker_survives_storage_errors(make_settings, monkeypatch):
    _, store, workspace, runner = setup(make_settings)
    monkeypatch.setattr(worker, "ERROR_BACKOFF", 0.05)
    failures = [2]  # the first two progress writes fail, as on a full disk
    real_set_progress = store.set_progress

    def flaky_set_progress(*args):
        if failures[0]:
            failures[0] -= 1
            raise sqlite3.OperationalError("database or disk is full")
        return real_set_progress(*args)

    monkeypatch.setattr(store, "set_progress", flaky_set_progress)
    unclaim_failures = [1]  # still failing when the worker first tries to requeue the job
    real_unclaim = store.unclaim

    def flaky_unclaim(job_id):
        if unclaim_failures[0]:
            unclaim_failures[0] -= 1
            raise sqlite3.OperationalError("database or disk is full")
        return real_unclaim(job_id)

    monkeypatch.setattr(store, "unclaim", flaky_unclaim)
    add_with_upload(store, workspace, make_job("a", 1.0))
    runner.start()
    try:
        deadline = time.monotonic() + 10
        while store.get("a").status != DONE:
            assert time.monotonic() < deadline, f"job is {store.get('a').status}"
            time.sleep(0.02)
    finally:
        runner.stop()
    # It was retried with its input intact, and the failed tries were not counted.
    assert store.get("a").attempts == 1 and workspace.result(store.get("a")).is_file()


def test_model_cache_keeps_one_model_per_worker(make_settings):
    _, _, _, runner = setup(make_settings)  # 1 worker
    general = runner.upscaler("general-x4")
    assert runner.upscaler("general-x4") is general
    runner.upscaler("anime-x4")
    assert runner.loaded_models() == ["anime-x4"]

    _, _, _, two = setup(make_settings, workers=2)
    for name in ("general-x4", "anime-x4", "general-x4"):
        two.upscaler(name)
    assert two.loaded_models() == ["anime-x4", "general-x4"]


def test_cancellation_of_a_deleted_running_job_survives_cleanup(make_settings):
    _, store, _, runner = setup(make_settings)
    store.add(make_job("a", 1.0))
    store.claim_next()
    runner._running.add("a")  # as while its worker is between tiles
    runner.cancel("a")
    store.delete("a")  # what DELETE does
    runner.cleanup(now=time.time())
    assert "a" in runner._cancelled


def test_files_that_cannot_be_deleted_yet_do_not_raise(make_settings, monkeypatch):
    _, store, workspace, runner = setup(make_settings)
    job = make_job("a", 1.0, status=DONE, finished_at=1.0)
    store.add(job)
    workspace.upload("a").write_bytes(b"x")
    workspace.result(job).write_bytes(b"x")
    real_unlink = type(workspace.root).unlink

    def locked(path, missing_ok=False):
        if path.name.startswith("a"):
            raise PermissionError("in use")  # what Windows says about an open file
        return real_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(type(workspace.root), "unlink", locked)
    assert workspace.remove(job) is False
    assert runner.cleanup(now=time.time()) == 1  # expired; its files are left for later
    monkeypatch.undo()
    assert workspace.result(job).exists()
    os.utime(workspace.result(job), (0, 0))
    os.utime(workspace.upload("a"), (0, 0))
    runner.cleanup(now=time.time())
    assert list(workspace.results.iterdir()) == [] and list(workspace.uploads.iterdir()) == []


def test_cleanup_removes_expired_jobs_and_orphans(make_settings):
    _, store, workspace, runner = setup(make_settings, result_ttl_hours=1)
    now = time.time()
    for job_id, finished in (("old", now - 7200), ("new", now - 60)):
        job = make_job(job_id, finished - 10, status=DONE, finished_at=finished)
        store.add(job)
        workspace.result(job).write_bytes(b"png")
    orphan = workspace.results / "ghost.png"
    orphan.write_bytes(b"png")
    os.utime(orphan, (now - 7200, now - 7200))
    fresh_upload = workspace.upload("in-flight")
    fresh_upload.write_bytes(b"png")

    assert runner.cleanup(now) == 1
    assert store.get("old") is None and store.get("new") is not None
    assert not orphan.exists() and fresh_upload.exists()
    assert sorted(p.name for p in workspace.results.iterdir()) == ["new.png"]
