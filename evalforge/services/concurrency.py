"""Crash-safe bounded concurrency limiters for LLM Gateway calls."""

import threading
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from typing import Protocol

from redis import Redis

_ACQUIRE_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local expires_at = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local token = ARGV[4]

redis.call('ZREMRANGEBYSCORE', key, '-inf', now)
local current = redis.call('ZCARD', key)
if current < limit then
    redis.call('ZADD', key, expires_at, token)
    local ttl = math.max(1, math.ceil(expires_at - now) + 5)
    redis.call('EXPIRE', key, ttl)
    return 1
end
return 0
"""


class GatewayConcurrencyLimitError(RuntimeError):
    """Raised when no concurrency permit is available within the wait timeout."""


class ConcurrencyLimiter(Protocol):
    """Protocol for acquiring a bounded execution slot."""

    def acquire(
        self,
        scope_key: str,
        limit: int,
        *,
        wait_seconds: float,
    ) -> Generator[None, None, None]: ...


class RedisConcurrencyLimiter:
    """Distributed lease-based semaphore backed by a Redis sorted set.

    Expired leases are pruned atomically on each acquire so crashed workers
    cannot permanently leak concurrency slots.
    """

    def __init__(
        self,
        redis_client: Redis,
        *,
        lease_seconds: float = 120.0,
        poll_interval_seconds: float = 0.05,
        key_prefix: str = "evalforge:concurrency",
    ) -> None:
        self._redis = redis_client
        self._lease_seconds = lease_seconds
        self._poll_interval_seconds = poll_interval_seconds
        self._key_prefix = key_prefix
        self._acquire_script = self._redis.register_script(_ACQUIRE_LUA)

    @contextmanager
    def acquire(
        self,
        scope_key: str,
        limit: int,
        *,
        wait_seconds: float,
    ) -> Generator[None, None, None]:
        redis_key = f"{self._key_prefix}:{scope_key}"
        token = str(uuid.uuid4())
        deadline = time.monotonic() + max(0.0, wait_seconds)
        acquired = False

        while True:
            now = time.time()
            expires_at = now + self._lease_seconds
            result = self._acquire_script(
                keys=[redis_key],
                args=[now, expires_at, limit, token],
            )
            if int(result) == 1:
                acquired = True
                break
            if time.monotonic() >= deadline:
                raise GatewayConcurrencyLimitError(
                    f"Concurrency limit ({limit}) reached for '{scope_key}'."
                )
            time.sleep(min(self._poll_interval_seconds, max(0.001, deadline - time.monotonic())))

        try:
            yield
        finally:
            if acquired:
                self._redis.zrem(redis_key, token)


class LocalConcurrencyLimiter:
    """In-process bounded semaphore limiter used in eager/unit-test environments."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._semaphores: dict[tuple[str, int], threading.BoundedSemaphore] = {}

    def _get_semaphore(self, scope_key: str, limit: int) -> threading.BoundedSemaphore:
        cache_key = (scope_key, limit)
        with self._guard:
            semaphore = self._semaphores.get(cache_key)
            if semaphore is None:
                semaphore = threading.BoundedSemaphore(limit)
                self._semaphores[cache_key] = semaphore
            return semaphore

    @contextmanager
    def acquire(
        self,
        scope_key: str,
        limit: int,
        *,
        wait_seconds: float,
    ) -> Generator[None, None, None]:
        semaphore = self._get_semaphore(scope_key, limit)
        acquired = semaphore.acquire(timeout=max(0.0, wait_seconds))
        if not acquired:
            raise GatewayConcurrencyLimitError(
                f"Concurrency limit ({limit}) reached for '{scope_key}'."
            )
        try:
            yield
        finally:
            semaphore.release()
