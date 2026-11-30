"""Background threads that run queued jobs, and removal of expired results."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path

from erivator.engine import Upscaler
from erivator.imageio import load_image, save_image
from erivator.models import resolve_model
from erivator.pipeline import ImageTooLarge, upscale_image

from .config import Settings
from .store import CANCELLED, DONE, FAILED, Job, JobStore

log = logging.getLogger("erivator_server")

EXTENSIONS = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}
_CLEANUP_INTERVAL = 600.0
_ORPHAN_AGE = 3600.0
# Seconds a worker waits after an unexpected error (such as a full disk) before retrying.
ERROR_BACKOFF = 5.0


class Workspace:
    """Where uploads and results live under the data folder."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.uploads = root / "uploads"
        self.results = root / "results"
        for folder in (self.uploads, self.results):
            folder.mkdir(parents=True, exist_ok=True)

    def upload(self, job_id: str) -> Path:
        return self.uploads / job_id

    def result(self, job: Job) -> Path:
        return self.results / f"{job.id}.{EXTENSIONS[job.format]}"

    def remove(self, job: Job) -> bool:
        """Delete a job's files. False if one could not be deleted yet (on Windows, while a
        download or the worker still has it open); cleanup removes it later as an orphan."""
        removed = [_unlink(path) for path in (self.upload(job.id), self.result(job))]
        return all(removed)


def _unlink(path: Path) -> bool:
    try:
        path.unlink(missing_ok=True)
        return True
    except OSError as e:
        log.warning("could not delete %s yet: %s", path.name, e)
        return False


class _Cancelled(Exception):
    pass


class _ShuttingDown(Exception):
    pass


class JobRunner:
    def __init__(self, settings: Settings, store: JobStore, workspace: Workspace) -> None:
        self.settings = settings
        self.store = store
        self.workspace = workspace
        # Most recently used last. Holds at most one model per worker: an ONNX Runtime
        # session keeps its working memory (about 1.4 GB for the large models) after a run,
        # so caching every model used would not fit a 3 GB container.
        self._upscalers: OrderedDict[str, Upscaler] = OrderedDict()
        self._models_lock = threading.Lock()
        self._jobs_lock = threading.Lock()
        self._cancelled: set[str] = set()
        self._running: set[str] = set()
        self._wake = threading.Condition()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        requeued, failed = self.store.requeue_running()
        if requeued:
            log.info("requeued %d job(s) interrupted by a restart", requeued)
        if failed:
            log.warning("failed %d job(s) that kept stopping the server", failed)
        for i in range(self.settings.workers):
            self._threads.append(
                threading.Thread(target=self._work, name=f"erivator-worker-{i}", daemon=True)
            )
        self._threads.append(
            threading.Thread(target=self._cleanup_loop, name="erivator-cleanup", daemon=True)
        )
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        """Stop the workers and wait for them.

        A running job stops at the end of its current tile and goes back to the queue; one
        already past its last tile finishes saving. Waiting matters: the caller closes the
        store next, and a worker still running then would lose its job. If the process is
        killed before this returns, the job stays marked running and is requeued on the
        next start.
        """
        self._stop.set()
        with self._wake:
            self._wake.notify_all()
        for thread in self._threads:
            thread.join()

    def notify(self) -> None:
        with self._wake:
            self._wake.notify()

    def cancel(self, job_id: str) -> None:
        """Ask a running job to stop at its next tile."""
        with self._jobs_lock:
            self._cancelled.add(job_id)

    def upscaler(self, model: str) -> Upscaler:
        """The session for ``model``, loading it and evicting the least recently used one
        beyond one per worker. A worker still using an evicted session keeps it alive until
        its job ends."""
        with self._models_lock:
            if model in self._upscalers:
                self._upscalers.move_to_end(model)
                return self._upscalers[model]
            while len(self._upscalers) >= self.settings.workers:
                # popitem's value is dropped at once, so the old session (and its working
                # memory) is freed before the new one is created.
                evicted = self._upscalers.popitem(last=False)[0]
                log.info("unloaded model %s", evicted)
            path = resolve_model(model, self.settings.models_dir)
            upscaler = Upscaler(path, threads=self.settings.threads or None)
            self._upscalers[model] = upscaler
            return upscaler

    def loaded_models(self) -> list[str]:
        with self._models_lock:
            return list(self._upscalers)

    def _work(self) -> None:
        # Jobs this worker could not put back in the queue yet (the store was failing).
        to_requeue: set[str] = set()
        while not self._stop.is_set():
            job = None
            try:
                for job_id in list(to_requeue):
                    self.store.unclaim(job_id)
                    to_requeue.discard(job_id)
                job = self.store.claim_next()
                if job is None:
                    with self._wake:
                        self._wake.wait(timeout=2.0)
                    continue
                self.run(job)
            except Exception:
                # Typically storage trouble (a full disk makes SQLite writes fail). Keep the
                # worker alive, put the job back once the store works again, and retry.
                log.exception("worker error; retrying in %.0fs", ERROR_BACKOFF)
                if job is not None:
                    to_requeue.add(job.id)
                self._stop.wait(ERROR_BACKOFF)

    def run(self, job: Job) -> None:
        upload = self.workspace.upload(job.id)
        dest = self.workspace.result(job)
        partial = dest.with_name(dest.name + ".part")
        # True once the job's end state is stored (or the job no longer exists). Only then
        # may its input go; otherwise a requeued job would find its input missing.
        recorded = False
        with self._jobs_lock:
            self._running.add(job.id)

        def progress(done: int, total: int) -> None:
            if self._stop.is_set():
                raise _ShuttingDown
            if job.id in self._cancelled:
                raise _Cancelled
            self.store.set_progress(job.id, done, total)

        started = time.perf_counter()
        try:
            image = load_image(upload)
            result = upscale_image(
                image,
                self.upscaler(job.model),
                scale=job.scale,
                max_output_pixels=self.settings.max_output_pixels,
                flatten_onto="white" if job.format == "JPEG" else None,
                progress=progress,
            )
            save_image(
                result, partial, fmt=job.format, quality=job.quality, icc_profile=image.icc_profile
            )
            partial.replace(dest)
            sizes = (image.width, image.height, *result.size)
            if sizes != (job.width, job.height, job.out_width, job.out_height):
                # The upload probe reads only the header, so a PNG with its rotation stored
                # after the pixels was recorded unrotated; keep what was really made.
                self.store.set_sizes(job.id, *sizes)
        except _ShuttingDown:
            self.store.unclaim(job.id)  # back in the queue; its input stays
        except _Cancelled:
            self.store.finish(job.id, CANCELLED)
            recorded = True
        except (ImageTooLarge, ValueError, OSError) as e:
            log.info("job %s failed: %s", job.id, e)
            self.store.finish(job.id, FAILED, str(e))
            recorded = True
        except sqlite3.Error:
            raise  # the store itself is failing; _work keeps the input and retries
        except Exception:
            log.exception("job %s failed unexpectedly", job.id)
            self.store.finish(job.id, FAILED, "internal error")
            recorded = True
        else:
            if self.store.finish(job.id, DONE):
                log.info("job %s done in %.1fs", job.id, time.perf_counter() - started)
            else:  # deleted while it was running
                _unlink(dest)
            recorded = True
        finally:
            _unlink(partial)
            if recorded:
                _unlink(upload)
            with self._jobs_lock:
                self._running.discard(job.id)
                self._cancelled.discard(job.id)

    def _cleanup_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.cleanup()
            except Exception:
                log.exception("cleanup failed")
            self._stop.wait(_CLEANUP_INTERVAL)

    def cleanup(self, now: float | None = None) -> int:
        """Delete expired jobs with their files, and files no job refers to. Returns the
        number of jobs deleted."""
        now = time.time() if now is None else now
        expired = self.store.finished_before(now - self.settings.result_ttl_seconds)
        for job in expired:
            self.workspace.remove(job)
            self.store.delete(job.id)
        with self._jobs_lock:
            # A running job may already be deleted from the store; it still needs its
            # cancellation and its files until its worker lets go of them.
            known = self.store.ids() | self._running
            self._cancelled.intersection_update(known)
        for folder in (self.workspace.uploads, self.workspace.results):
            for path in folder.iterdir():
                job_id = path.name.split(".", 1)[0]
                if job_id in known:
                    continue
                try:
                    old = path.stat().st_mtime < now - _ORPHAN_AGE
                except FileNotFoundError:
                    continue
                if old:
                    _unlink(path)
        return len(expired)
