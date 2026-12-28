from __future__ import annotations

from uncaps.rate_limit import SlidingWindowRateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_rate_limiter_enforces_window_and_recovers() -> None:
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0, clock=clock)

    assert limiter.check(42) == (True, 0.0)
    clock.advance(2.0)
    assert limiter.check(42) == (True, 0.0)

    allowed, retry_after = limiter.check(42)
    assert allowed is False
    assert 7.5 <= retry_after <= 8.5

    # Different user is unaffected.
    assert limiter.check(99) == (True, 0.0)

    # First request expires at t=10.0.
    clock.advance(8.1)
    assert limiter.check(42) == (True, 0.0)
