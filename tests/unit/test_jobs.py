"""T20 (logic): single worker, de-duplication, cancel, failure reporting."""
import time

from backend.jobs import JobManager


def wait(j, s=5):
    t = time.time()
    while j.status in ("queued", "running") and time.time() - t < s:
        time.sleep(0.02)
    return j


def test_runs_and_reports_progress():
    m = JobManager()
    j = m.submit("k", "t", lambda sink, cancelled: (sink({"progress": 0.5, "stage": "x"}), {"ok": 1})[1])
    assert wait(j).status == "done" and j.result == {"ok": 1} and j.progress == 1.0
    m.shutdown()


def test_dedup_same_target_kind():
    m = JobManager()
    slow = lambda sink, cancelled: time.sleep(0.3) or {}
    a = m.submit("process", "s1", slow); b = m.submit("process", "s1", slow)
    assert a is b
    wait(a); m.shutdown()


def test_cancel_running_job():
    m = JobManager()

    def long(sink, cancelled):
        for _ in range(200):
            if cancelled():
                raise RuntimeError("stop")
            time.sleep(0.01)
        return {}
    j = m.submit("process", "s2", long)
    time.sleep(0.05)
    assert m.cancel(j.id)
    assert wait(j).status == "cancelled"
    m.shutdown()


def test_failure_message_kept():
    m = JobManager()
    j = m.submit("x", "y", lambda s, c: 1 / 0)
    assert wait(j).status == "failed" and "division" in j.error
    m.shutdown()


def test_queue_full_is_refused_not_piled_up():
    """T28: a full queue refuses new work with a clear message instead of growing without bound."""
    import pytest
    from backend import jobs as jobs_mod
    m = JobManager()
    gate = __import__("threading").Event()
    m.submit("block", "running", lambda s, c: gate.wait(5) or {})
    time.sleep(0.1)
    for i in range(jobs_mod.MAX_QUEUE):
        m.submit("k", f"t{i}", lambda s, c: {})
    with pytest.raises(RuntimeError, match="queue is full"):
        m.submit("k", "overflow", lambda s, c: {})
    gate.set(); m.shutdown()
