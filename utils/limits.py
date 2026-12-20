"""Resource protection: a single compute slot and a small per-client rate limiter.

Why a compute slot?  On a 512 MB host two concurrent t-SNE/PCA runs can exhaust
memory. The slot allows ONE expensive analysis per process; a second request
gets an immediate, friendly 503 "busy" response instead of queueing.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from typing import Iterator

from threadpoolctl import threadpool_limits

from utils.errors import BusyError, RateLimitError


class ComputeSlot:
    def __init__(self, cpu_threads: int) -> None:
        self._sem = threading.BoundedSemaphore(1)
        self._threads = max(1, cpu_threads)

    @contextmanager
    def acquire(self) -> Iterator[None]:
        """Non-blocking acquire; also caps BLAS/OpenMP threads while computing."""
        if not self._sem.acquire(blocking=False):
            raise BusyError("Another analysis is running on this server. Please retry in a few seconds.", code="busy")
        try:
            with threadpool_limits(limits=self._threads):
                yield
        finally:
            self._sem.release()

    def is_busy(self) -> bool:
        if self._sem.acquire(blocking=False):
            self._sem.release()
            return False
        return True


class RateLimiter:
    """Sliding-window limiter keyed by client id. Memory is bounded (LRU of clients)."""

    def __init__(self, per_minute: int, window_seconds: float = 60.0, max_clients: int = 2048) -> None:
        self._limit = per_minute
        self._window = window_seconds
        self._max_clients = max_clients
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def check(self, client: str) -> None:
        now = time.monotonic()
        with self._lock:
            q = self._hits.get(client)
            if q is None:
                q = deque()
                self._hits[client] = q
            self._hits.move_to_end(client)
            while len(self._hits) > self._max_clients:
                self._hits.popitem(last=False)
            while q and now - q[0] > self._window:
                q.popleft()
            if len(q) >= self._limit:
                retry = max(1, int(self._window - (now - q[0])))
                raise RateLimitError(f"Too many requests. Try again in about {retry} s.", code="rate_limited", details={"retry_after": retry})
            q.append(now)
