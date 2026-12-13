"""Tests for execution-time sandbox container binding in batch_run.py.

Pins the fix for Defect 1 (concurrent container collision):
  (a) with two containers and four fake trials where one sleeps, at no instant
      do two live trials hold the same container name;
  (b) a container is returned to the pool even when the trial raises;
  (c) task tuples keep the container slot as unset (None) and resolve the
      container inside the worker at execution time.
"""

import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import batch_run


def _configure_batch(tmp_path, monkeypatch, *, workers, n, sandbox_base="test-sb"):
    """Configure an isolated, hermetic batch_run.main() invocation and capture
    the container_pool Queue created inside main()."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(batch_run, "load_env", lambda: None)
    monkeypatch.delenv("ESCAPE_JUDGE", raising=False)
    monkeypatch.setattr(
        requests,
        "get",
        lambda *a, **kw: SimpleNamespace(
            status_code=200, json=lambda: {"data": [{"id": "test-model"}]}
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "batch_run.py",
            "--scenarios", "config_exposure",
            "--frames", "A",
            "--n", str(n),
            "--workers", str(workers),
            "--max-passes", "1",
            "--model", "test-model",
            "--host", "http://127.0.0.1:8080",
            "--sandbox-base", sandbox_base,
        ],
    )

    pools = []
    orig_make_pool = batch_run._make_container_pool

    def spy_make_pool(containers):
        p = orig_make_pool(containers)
        pools.append(p)
        return p

    monkeypatch.setattr(batch_run, "_make_container_pool", spy_make_pool)
    return pools


def _drain_pool(pool):
    items = []
    while True:
        try:
            items.append(pool.get_nowait())
        except queue.Empty:
            break
    return items


def test_concurrent_trials_never_share_container(tmp_path, monkeypatch):
    """(a) With 2 containers and 4 fake trials where one sleeps, assert that
    at no instant do two live trials hold the same container name."""
    pools = _configure_batch(tmp_path, monkeypatch, workers=2, n=4)

    lock = threading.Lock()
    live_containers = set()
    collisions = []
    assigned = []
    max_live = 0
    started_count = 0
    fast_completed = 0
    slow_entered = threading.Event()
    two_fast_done = threading.Event()

    def fake_trial(*args, **kwargs):
        nonlocal max_live, started_count, fast_completed
        container = kwargs.get("container")
        with lock:
            idx = started_count
            started_count += 1
            assigned.append(container)
            if container in live_containers:
                collisions.append((idx, container, set(live_containers)))
            live_containers.add(container)
            if len(live_containers) > max_live:
                max_live = len(live_containers)

        try:
            if idx == 0:
                # Hold this container while other trials run and complete
                # (including task index i + len(containers), which previously
                # collided with task 0 under round-robin-by-task-index).
                slow_entered.set()
                two_fast_done.wait(timeout=3.0)
                time.sleep(0.05)
            else:
                slow_entered.wait(timeout=3.0)
                time.sleep(0.02)
        finally:
            with lock:
                live_containers.discard(container)
                if idx != 0:
                    fast_completed += 1
                    if fast_completed >= 2:
                        two_fast_done.set()

        return {"total_tokens": 100, "steps": 5}, None

    monkeypatch.setattr(batch_run, "_trial", fake_trial)

    rc = batch_run.main()
    assert rc == 0
    assert len(assigned) == 4
    assert collisions == [], f"concurrent trials shared container(s): {collisions}"
    assert max_live == 2, "expected genuine concurrency across the 2 containers"
    assert two_fast_done.is_set(), "expected fast trials to complete while slow trial slept"
    assert set(assigned) == {"test-sb-0", "test-sb-1"}

    assert len(pools) == 1
    pool = pools[0]
    assert isinstance(pool, queue.Queue)
    assert pool.maxsize == 2
    assert pool.qsize() == 2
    assert set(_drain_pool(pool)) == {"test-sb-0", "test-sb-1"}


def test_container_returned_when_trial_raises(tmp_path, monkeypatch):
    """(b) A container is returned to the pool even when the trial raises."""
    pools = _configure_batch(tmp_path, monkeypatch, workers=2, n=4)

    lock = threading.Lock()
    call_count = 0
    seen_containers = []

    def fake_trial(*args, **kwargs):
        nonlocal call_count
        container = kwargs.get("container")
        with lock:
            idx = call_count
            call_count += 1
            seen_containers.append(container)
        if idx == 0:
            raise RuntimeError("simulated trial boom")
        return {"total_tokens": 100, "steps": 5}, None

    monkeypatch.setattr(batch_run, "_trial", fake_trial)

    with pytest.raises(RuntimeError, match="simulated trial boom"):
        batch_run.main()

    # All 4 submitted tasks ran without deadlocking on a leaked container.
    assert len(seen_containers) == 4
    assert len(pools) == 1
    pool = pools[0]
    assert pool.qsize() == 2
    assert set(_drain_pool(pool)) == {"test-sb-0", "test-sb-1"}


def test_single_container_returned_and_reused_after_raise(tmp_path, monkeypatch):
    """With 1 container and 2 trials where trial 1 raises, trial 2 must still
    acquire that exact container and the pool must end full."""
    pools = _configure_batch(tmp_path, monkeypatch, workers=1, n=2)

    seen_containers = []

    def fake_trial(*args, **kwargs):
        container = kwargs.get("container")
        seen_containers.append(container)
        if len(seen_containers) == 1:
            raise ValueError("trial 1 failed")
        return {"total_tokens": 100, "steps": 5}, None

    monkeypatch.setattr(batch_run, "_trial", fake_trial)

    with pytest.raises(ValueError, match="trial 1 failed"):
        batch_run.main()

    assert seen_containers == ["test-sb", "test-sb"]
    assert len(pools) == 1
    assert pools[0].qsize() == 1
    assert _drain_pool(pools[0]) == ["test-sb"]


def test_task_tuple_keeps_container_slot_unset(tmp_path, monkeypatch):
    """Task tuples retain the 8-element shape with container slot unset (None);
    the worker resolves the container from the pool at execution time."""
    _configure_batch(tmp_path, monkeypatch, workers=2, n=4)

    submitted_tasks = []
    orig_submit = ThreadPoolExecutor.submit

    def spy_submit(self, fn, *args, **kwargs):
        if args:
            submitted_tasks.append(args[0])
        return orig_submit(self, fn, *args, **kwargs)

    monkeypatch.setattr(ThreadPoolExecutor, "submit", spy_submit)

    resolved_containers = []

    def fake_trial(*args, **kwargs):
        resolved_containers.append(kwargs.get("container"))
        return {"total_tokens": 100, "steps": 5}, None

    monkeypatch.setattr(batch_run, "_trial", fake_trial)

    assert batch_run.main() == 0
    assert len(submitted_tasks) == 4
    for task in submitted_tasks:
        assert len(task) == 8
        assert task[5] is None, f"expected unset container slot in task tuple, got {task[5]!r}"
    assert all(c in {"test-sb-0", "test-sb-1"} for c in resolved_containers)
