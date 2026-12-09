"""
Thread-safe sliding-window rate limiter for the public demo.

Streamlit has no request middleware, so app.py checks two limiters before
running the agent: one per client (IP address when available, otherwise the
browser session) and one global ceiling that protects provider credits even
when many clients arrive at once.
"""
import threading
import time
from collections import defaultdict, deque


class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int, window_seconds: float = 60.0, clock=time.monotonic):
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock
        self._hits = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, q: deque, now: float):
        while q and now - q[0] >= self.window_seconds:
            q.popleft()

    def check(self, key: str) -> tuple:
        """
        Record a request for `key` if allowed.
        Returns (allowed, retry_after_seconds).
        """
        now = self._clock()
        with self._lock:
            q = self._hits[key]
            self._prune(q, now)
            if len(q) >= self.max_requests:
                return False, max(0.0, self.window_seconds - (now - q[0]))
            q.append(now)
            # Keep memory bounded: drop keys with no recent hits.
            if len(self._hits) > 10_000:
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]
            return True, 0.0
