"""Tests for bounded concurrency limiters."""

import threading
import time

import pytest

from evalforge.services.concurrency import (
    GatewayConcurrencyLimitError,
    LocalConcurrencyLimiter,
    RedisConcurrencyLimiter,
)


def test_local_concurrency_limiter_bounds_parallelism_and_times_out() -> None:
    limiter = LocalConcurrencyLimiter()
    lock = threading.Lock()
    active = 0
    peak = 0

    def worker() -> None:
        nonlocal active, peak
        with limiter.acquire("run:test", 2, wait_seconds=2.0):
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.05)
            with lock:
                active -= 1

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert peak == 2

    with (
        limiter.acquire("run:timeout", 1, wait_seconds=0.5),
        pytest.raises(GatewayConcurrencyLimitError),
        limiter.acquire("run:timeout", 1, wait_seconds=0.02),
    ):
        pass


class _FakeRedis:
    """Minimal sorted-set fake simulating the atomic Redis lease Lua script."""

    def __init__(self) -> None:
        self._zsets: dict[str, dict[str, float]] = {}

    def register_script(self, _script: str):
        def _run(*, keys: list[str], args: list[object]) -> int:
            key = keys[0]
            now = float(args[0])
            expires_at = float(args[1])
            limit = int(args[2])
            token = str(args[3])
            bucket = self._zsets.setdefault(key, {})
            expired = [member for member, score in bucket.items() if score <= now]
            for member in expired:
                del bucket[member]
            if len(bucket) < limit:
                bucket[token] = expires_at
                return 1
            return 0

        return _run

    def zrem(self, key: str, member: str) -> None:
        self._zsets.get(key, {}).pop(member, None)

    def force_expire_all(self, key: str) -> None:
        bucket = self._zsets.get(key, {})
        for member in list(bucket):
            bucket[member] = 0.0


def test_redis_concurrency_limiter_leases_and_recovers_expired_slots() -> None:
    fake_redis = _FakeRedis()
    limiter = RedisConcurrencyLimiter(
        fake_redis,  # type: ignore[arg-type]
        lease_seconds=10.0,
        poll_interval_seconds=0.005,
    )

    with limiter.acquire("run:1", 1, wait_seconds=0.1):
        # Slot occupied -> acquisition times out.
        with (
            pytest.raises(GatewayConcurrencyLimitError),
            limiter.acquire("run:1", 1, wait_seconds=0.02),
        ):
            pass

        # Simulate crashed worker whose lease expired -> slot becomes available again.
        fake_redis.force_expire_all("evalforge:concurrency:run:1")
        with limiter.acquire("run:1", 1, wait_seconds=0.1):
            pass

    # After context exit, slot is released cleanly.
    with limiter.acquire("run:1", 1, wait_seconds=0.1):
        pass
