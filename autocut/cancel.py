"""Stopping a cut that is under way.

The worker cuts one job at a time. While it does, every ffmpeg/ffprobe it starts (directly or from its helper threads)
is remembered here, so Cancel can kill them at once instead of waiting for a long render to finish. Python work in
between (Whisper, Claude calls) stops at the next progress report via check(), and any new ffmpeg the job tries to
start afterwards is refused, so the helper threads wind down quickly too.
"""
from __future__ import annotations

import os
import subprocess
import threading

_lock = threading.Lock()
_current: str | None = None             # job being cut right now
_wanted: set[str] = set()               # jobs someone asked to cancel
_procs: list[subprocess.Popen] = []     # ffmpeg/ffprobe started for the current job
_TOOLS = {"ffmpeg", "ffprobe"}


class Cancelled(BaseException):
    """Raised inside a job that was cancelled. A BaseException, so the pipeline's many `except Exception` fallbacks
    (Claude error -> simple picker, and so on) don't swallow it and carry on."""


def _is_tool(args) -> bool:
    first = args[0] if isinstance(args, (list, tuple)) and args else args if isinstance(args, str) else ""
    name = os.path.basename(str(first).strip('"').split(" ")[0]).lower()
    return name.removesuffix(".exe") in _TOOLS


WORKER_NAME = "cut-worker"


def _job_thread() -> bool:
    """The worker itself or one of the pipeline's thread pools. Other threads (posting, rewriting another job's
    captions) are left alone."""
    name = threading.current_thread().name
    return name == WORKER_NAME or name.startswith("ThreadPoolExecutor")


class _TrackedPopen(subprocess.Popen):
    def __init__(self, args, *a, **kw):
        track = _current is not None and _is_tool(args) and _job_thread()
        if track:
            check()                      # a cancelled job starts no new ffmpeg
        super().__init__(args, *a, **kw)
        if track:
            with _lock:
                _procs[:] = [p for p in _procs if p.poll() is None]
                _procs.append(self)
                late = _current in _wanted
            if late:                     # cancelled between the check above and now
                _kill(self)


def install() -> None:
    """Route every subprocess.run/Popen in this program through _TrackedPopen (subprocess.run looks Popen up at call
    time). Only ffmpeg/ffprobe started while a job is being cut are tracked; nothing else changes."""
    if subprocess.Popen is not _TrackedPopen:
        subprocess.Popen = _TrackedPopen


def _kill(p: subprocess.Popen) -> None:
    try:
        if p.poll() is None:
            p.kill()
    except OSError:
        pass


def begin(job_id: str) -> None:
    global _current
    with _lock:
        _current = job_id
        _procs.clear()


def end(job_id: str) -> None:
    global _current
    with _lock:
        if _current == job_id:
            _current = None
        _procs.clear()
        _wanted.discard(job_id)


def request(job_id: str) -> bool:
    """Ask for job_id to stop. True if it is being cut right now (its ffmpegs are killed at once)."""
    with _lock:
        _wanted.add(job_id)
        running = _current == job_id
        procs = list(_procs) if running else []
    for p in procs:
        _kill(p)
    return running


def wanted(job_id: str) -> bool:
    with _lock:
        return job_id in _wanted


def forget(job_id: str) -> None:
    with _lock:
        _wanted.discard(job_id)


def interruptible(fn, on_cancel=None):
    """Run fn() (e.g. a Claude request) so Cancel doesn't have to wait for it: in a job thread it runs on a helper
    thread while this one watches for Cancel, which calls on_cancel() (close the request) and raises Cancelled at
    once. The helper is left to finish or fail on its own; its result is thrown away. Elsewhere fn() runs as usual."""
    job = _current
    if job is None or not _job_thread():
        return fn()
    box: dict = {}

    def go():
        try:
            box["r"] = fn()
        except BaseException as e:   # noqa: BLE001 - handed back to the caller below
            box["e"] = e

    t = threading.Thread(target=go, name="claude-call", daemon=True)
    t.start()
    while t.is_alive():
        t.join(0.2)
        if job in _wanted:
            if on_cancel:
                try:
                    on_cancel()
                except Exception:
                    pass
            raise Cancelled()
    if "e" in box:
        raise box["e"]
    return box["r"]


def check() -> None:
    """Raise Cancelled if the job being cut was cancelled (only in the job's own threads). Cheap; call it often."""
    if _current is not None and _current in _wanted and _job_thread():
        raise Cancelled()
