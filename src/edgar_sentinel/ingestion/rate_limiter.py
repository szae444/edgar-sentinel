"""Shared token-bucket rate limiter enforcing SEC EDGAR's <= 10 req/s policy."""

from __future__ import annotations

import threading
import time


class TokenBucketRateLimiter:
    """Thread-safe token-bucket limiter (defaults to 8 req/s for SEC EDGAR safety)."""

    def __init__(self, rate_per_second: float = 8.0, capacity: float = 8.0) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be positive")
        self.rate = rate_per_second
        self.capacity = max(1.0, capacity)
        self._tokens = self.capacity
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()
        self.total_acquired = 0
        self.total_wait_seconds = 0.0

    def acquire(self, tokens: float = 1.0) -> float:
        """Block until `tokens` are available. Returns seconds waited."""
        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self._last_refill
                if elapsed > 0:
                    self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
                    self._last_refill = now

                if self._tokens >= tokens:
                    self._tokens -= tokens
                    self.total_acquired += 1
                    self.total_wait_seconds += waited
                    return waited

                needed = tokens - self._tokens
                sleep_for = needed / self.rate

            time.sleep(sleep_for)
            waited += sleep_for
