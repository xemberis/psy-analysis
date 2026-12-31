"""A single cancellable Python compute process, separate from the HTTP server."""

from __future__ import annotations

import multiprocessing as mp
import logging
import os
from queue import Empty, Queue
import threading
import time
from typing import Callable


_PREPARE = object()
_STARTUP_IDLE_SECONDS = 45
_IDLE_SECONDS = 15 * 60


def _work(root, conn, ready, preload):
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    from .store import Store
    from .engine import analyze

    if preload:
        # Load the same dependencies as a saved plan. Do not open a project,
        # synthesize a result, or touch a participant table to prepare the process.
        try:
            import pyarrow.parquet  # noqa: F401
            import pyarrow.dataset  # noqa: F401 - loaded on the first read_parquet
            from src.analysis import runner  # noqa: F401
            from src.output import formatter, result_tables  # noqa: F401
        except ImportError:
            # A missing optional path should affect only jobs that actually use it.
            pass
    ready.value = 1
    store = Store(root)
    try:
        while True:
            item = conn.recv()
            if item is None:
                return
            pid, asset, plan = item
            try:
                result = analyze(store.frame(pid, asset), plan)
                conn.send(("success", result))
            except (ValueError, KeyError, ArithmeticError) as exc:
                conn.send(("failed", str(exc)[:320]))
            except Exception:
                conn.send(
                    ("failed", "统计计算未完成，请检查变量类型、样本量和方法设置。")
                )
            finally:
                del item, plan, asset
                result = None
    except (EOFError, BrokenPipeError):
        return
    finally:
        conn.close()


class ComputeQueue:
    def __init__(self, root, claim: Callable, finish: Callable):
        self.root, self.claim, self.finish = root, claim, finish
        self.jobs = Queue()
        self.stop = threading.Event()
        self.skip = threading.Event()
        self.current = None
        self._starting = threading.Event()
        self._prepare_lock = threading.Lock()
        self._startup_only = False
        self._ready = None
        self._last_used = 0.0
        self.process = self.pipe = None
        self.thread = threading.Thread(
            target=self._loop, daemon=True, name="desk-queue"
        )
        self.thread.start()

    def prepare(self, *, startup=False):
        """Start one process. Opening data promotes an in-flight startup request."""
        with self._prepare_lock:
            if self.stop.is_set():
                return
            if self._starting.is_set() or self._ready is not None:
                if not startup:
                    self._startup_only = False
                    self._last_used = time.monotonic()
                return
            self._startup_only = startup
            self._starting.set()
            self.jobs.put(_PREPARE)

    def _expired(self):
        with self._prepare_lock:
            limit = _STARTUP_IDLE_SECONDS if self._startup_only else _IDLE_SECONDS
            if self.process.is_alive() and time.monotonic() - self._last_used < limit:
                return False
            # A prepare arriving during teardown must queue a new process.
            # Never hold the lock while terminating or joining the old one.
            self._ready = None
            return True

    def status(self):
        ready = self._ready
        active = self.current is not None
        if ready is not None and ready.value:
            state = "running" if active else "ready"
        elif active or ready is not None or self._starting.is_set():
            state = "preparing"
        else:
            state = "idle"
        return {"state": state, "active": active}

    def _start(self, *, preload=False):
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self._ready = ctx.Value("b", 0, lock=False)
        self.process = ctx.Process(
            target=_work, args=(self.root, child, self._ready, preload), daemon=True
        )
        try:
            self.process.start()
            self._last_used = time.monotonic()
        finally:
            child.close()

    def _end(self):
        self._ready = None
        proc, pipe = self.process, self.pipe
        self.process = self.pipe = None
        try:
            if proc is not None and proc.pid:
                if proc.is_alive():
                    proc.terminate()
                proc.join(timeout=3)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=1)
                if not proc.is_alive():
                    proc.close()
        finally:
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def _compute(self, job):
        if not self.process or not self.process.is_alive():
            self._end()
            self._start()
        self.pipe.send(job)
        while not self.stop.is_set() and not self.skip.is_set():
            if self.pipe.poll(0.1):
                return self.pipe.recv()
            if not self.process.is_alive():
                raise EOFError()
        self._end()
        return ("interrupted" if self.stop.is_set() else "cancelled", "任务已终止")

    def _loop(self):
        try:
            while not self.stop.is_set():
                try:
                    identity = self.jobs.get(timeout=1 if self.process else None)
                except Empty:
                    if self._expired():
                        self._end()
                    continue
                if identity is None:
                    break
                if identity is _PREPARE:
                    try:
                        if not self.stop.is_set() and not self.process:
                            self._start(preload=True)
                    except Exception:
                        self._end()
                        logging.getLogger(__name__).warning(
                            "Worker preparation failed; retrying on demand"
                        )
                    finally:
                        self._starting.clear()
                    continue
                self.skip.clear()
                self.current = identity
                try:
                    job = self.claim(*identity)
                    if job:
                        self._startup_only = False
                        status, output = self._compute(job)
                        self.finish(*identity, status, output)
                except Exception as exc:
                    logging.getLogger(__name__).error(
                        "Task %s failed in queue (%s)", identity[-1], type(exc).__name__
                    )
                    self._end()
                    try:
                        self.finish(
                            *identity,
                            "failed",
                            "计算进程已停止或结果无法保存，请检查输入后重试。",
                        )
                    except Exception:
                        # A damaged/missing project must not stop unrelated work.
                        logging.getLogger(__name__).error(
                            "Unable to commit task %s", identity[-1]
                        )
                finally:
                    self._last_used = time.monotonic()
                    self.current = None
        finally:
            self._starting.clear()
            self._end()

    def cancel(self, identity):
        if self.current == identity:
            self.skip.set()

    def close(self):
        self.stop.set()
        self.jobs.put(None)
        self.thread.join(timeout=6)
