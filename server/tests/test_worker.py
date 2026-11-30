"""Job store and runner, without HTTP and without background threads."""

import os
import time

from server_helpers import image_bytes

from erivator_server.store import CANCELLED, DONE, QUEUED, RUNNING, Job, JobStore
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
    assert store.requeue_running() == 1
    assert store.get("a").status == QUEUED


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


def test_shutdown_leaves_the_job_for_the_next_start(make_settings):
    _, store, workspace, runner = setup(make_settings)
    add_with_upload(store, workspace, make_job("a", 1.0))
    runner._stop.set()
    runner.run(store.claim_next())
    assert store.get("a").status == RUNNING
    assert workspace.upload("a").exists()
    assert store.requeue_running() == 1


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
