"""Background jobs: one worker thread so heavy inference never runs twice at once on a fanless laptop.

Each job has a progress record and a cancel flag polled by every pipeline stage. The queue is
bounded; submitting when it is full is refused instead of piling up work.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

log = logging.getLogger("phantom.jobs")
MAX_QUEUE = 8


@dataclass
class Job:
    id: str
    kind: str
    target: str
    fn: Callable
    status: str = "queued"  # queued | running | done | failed | cancelled
    progress: float = 0.0
    stage: str = ""
    text: str = ""
    error: str | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    result: dict | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def public(self) -> dict:
        return {"id": self.id, "kind": self.kind, "target": self.target, "status": self.status,
                "progress": round(self.progress, 4), "stage": self.stage, "text": self.text, "error": self.error,
                "elapsed": round((self.finished or time.time()) - (self.started or time.time()), 1) if self.started else 0.0}


class JobManager:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.q: queue.Queue[Job] = queue.Queue(maxsize=MAX_QUEUE)
        self._thread = threading.Thread(target=self._worker, name="phantom-worker", daemon=True)
        self._stop = threading.Event()
        self._thread.start()

    def submit(self, kind: str, target: str, fn: Callable[[Callable[[dict], None], Callable[[], bool]], dict]) -> Job:
        for j in self.jobs.values():
            if j.target == target and j.kind == kind and j.status in ("queued", "running"):
                return j
        job = Job(id=uuid.uuid4().hex[:10], kind=kind, target=target, fn=fn)
        try:
            self.q.put_nowait(job)
        except queue.Full:
            raise RuntimeError("The processing queue is full; wait for the current jobs to finish.")
        self.jobs[job.id] = job
        return job

    def cancel(self, job_id: str) -> bool:
        j = self.jobs.get(job_id)
        if not j or j.status not in ("queued", "running"):
            return False
        j.cancel_event.set()
        if j.status == "queued":
            j.status = "cancelled"
        return True

    def for_target(self, target: str) -> list[dict]:
        return [j.public() for j in self.jobs.values() if j.target == target]

    def active(self) -> list[dict]:
        return [j.public() for j in self.jobs.values() if j.status in ("queued", "running")]

    def _worker(self):
        while not self._stop.is_set():
            try:
                job = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            if job.status == "cancelled":
                continue
            job.status, job.started = "running", time.time()

            def sink(p: dict, job=job):
                job.progress = float(p.get("progress", job.progress))
                job.stage = p.get("stage", job.stage)
                job.text = p.get("text", job.text)

            try:
                job.result = job.fn(sink, job.cancel_event.is_set)
                job.status = "done"
                job.progress = 1.0
            except Exception as exc:  # noqa: BLE001 - reported to the UI
                if job.cancel_event.is_set():
                    job.status = "cancelled"
                    job.error = "Cancelled"
                else:
                    job.status = "failed"
                    job.error = str(exc)[:500]
                    log.exception("job %s failed", job.id)
            finally:
                job.finished = time.time()

    def shutdown(self):
        for j in self.jobs.values():
            j.cancel_event.set()
        self._stop.set()
