"""Per-user sliding-window rate limiter with bounded memory."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable


class SlidingWindowRateLimiter:
    """Allow at most `max_requests` per user within any `window_seconds` window."""

    def __init__(
        self,
        max_requests: int = 6,
        window_seconds: float = 60.0,
        max_tracked_users: int = 5000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._max_tracked_users = max_tracked_users
        self._clock = clock
        self._buckets: dict[int, deque[float]] = {}
        self._ops_since_cleanup = 0

    def _cleanup(self, now: float) -> None:
        cutoff = now - self._window_seconds
        stale = [uid for uid, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
        for uid in stale:
            self._buckets.pop(uid, None)
        if len(self._buckets) > self._max_tracked_users:
            # Drop oldest-active users to guarantee bounded memory.
            by_last = sorted(self._buckets.items(), key=lambda item: item[1][-1])
            for uid, _ in by_last[: len(self._buckets) - self._max_tracked_users]:
                self._buckets.pop(uid, None)

    def check(self, user_id: int) -> tuple[bool, float]:
        """Check and record a request for `user_id`.

        Returns (allowed, retry_after_seconds).
        """
        now = self._clock()
        self._ops_since_cleanup += 1
        if self._ops_since_cleanup >= 256 or len(self._buckets) > self._max_tracked_users:
            self._cleanup(now)
            self._ops_since_cleanup = 0

        bucket = self._buckets.get(user_id)
        if bucket is None:
            bucket = deque()
            self._buckets[user_id] = bucket

        cutoff = now - self._window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self._max_requests:
            retry_after = max(0.5, (bucket[0] + self._window_seconds) - now)
            return False, retry_after

        bucket.append(now)
        return True, 0.0
