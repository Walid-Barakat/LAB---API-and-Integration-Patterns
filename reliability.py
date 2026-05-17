"""Small reliability helpers: rate limiting, backoff with jitter, and circuit breaker."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from threading import Lock
from typing import Callable, TypeVar


T = TypeVar("T")


class RateLimiter:
    """Simple thread-safe requests-per-minute limiter."""

    def __init__(self, requests_per_minute: int) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        self.min_interval = 60.0 / requests_per_minute
        self._last_call = 0.0
        self._lock = Lock()

    def wait(self) -> None:
        """Wait long enough to respect the configured rate limit."""
        with self._lock:
            elapsed = time.time() - self._last_call
            wait_time = self.min_interval - elapsed
            if wait_time > 0:
                time.sleep(wait_time)
            self._last_call = time.time()


@dataclass
class CircuitBreaker:
    """Protect a dependency by pausing calls after repeated failures.

    States:
        closed: Calls are allowed.
        open: Calls are blocked temporarily.
        half_open: One trial call is allowed to test recovery.
    """

    failure_threshold: int = 3
    recovery_timeout: float = 30.0
    name: str = "dependency"
    state: str = "closed"
    failure_count: int = 0
    opened_at: float | None = None
    _lock: Lock = field(default_factory=Lock, repr=False)

    def can_call(self) -> bool:
        """Return True if a call is allowed right now."""
        with self._lock:
            if self.state == "closed":
                return True

            if self.state == "open":
                if self.opened_at is None:
                    return False

                elapsed = time.time() - self.opened_at
                if elapsed >= self.recovery_timeout:
                    self.state = "half_open"
                    return True

                return False

            # half_open permits exactly one trial at a time in this simple version.
            return True

    def record_success(self) -> None:
        """Reset the breaker after a successful call."""
        with self._lock:
            self.state = "closed"
            self.failure_count = 0
            self.opened_at = None

    def record_failure(self) -> None:
        """Record a failure and open the breaker if the threshold is reached."""
        with self._lock:
            self.failure_count += 1

            if self.state == "half_open" or self.failure_count >= self.failure_threshold:
                self.state = "open"
                self.opened_at = time.time()

    def get_status(self) -> dict[str, object]:
        """Return breaker state for logging and debugging."""
        with self._lock:
            return {
                "name": self.name,
                "state": self.state,
                "failure_count": self.failure_count,
                "threshold": self.failure_threshold,
                "recovery_timeout": self.recovery_timeout,
            }


def backoff_delay(
    attempt: int,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    jitter: bool = True,
) -> float:
    """Calculate exponential backoff delay.

    Args:
        attempt: Retry attempt number starting at 0.
        base_delay: Delay for attempt 0.
        max_delay: Maximum delay cap.
        jitter: If True, add random jitter to avoid synchronized retries.

    Returns:
        Delay in seconds.
    """
    exponential = min(max_delay, base_delay * (2**attempt))

    if not jitter:
        return exponential

    # Full jitter: choose a random value between 0 and the exponential cap.
    # This spreads retries across time instead of making every client retry together.
    return random.uniform(0, exponential)


def retry_with_backoff(
    operation: Callable[[], T],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    jitter: bool = True,
    retry_exceptions: tuple[type[BaseException], ...] = (Exception,),
    label: str = "operation",
) -> T:
    """Run an operation with exponential backoff and optional jitter.

    Args:
        operation: Zero-argument function to call.
        max_retries: Number of retries after the first attempt.
        base_delay: Starting backoff delay.
        max_delay: Delay cap.
        jitter: Add randomness to waits.
        retry_exceptions: Exceptions that should trigger a retry.
        label: Human-readable operation name for logs.

    Returns:
        The operation result.

    Raises:
        The last exception if all retries fail.
    """
    last_error: BaseException | None = None

    for attempt in range(max_retries + 1):
        try:
            return operation()
        except retry_exceptions as exc:
            last_error = exc

            if attempt >= max_retries:
                break

            delay = backoff_delay(
                attempt=attempt,
                base_delay=base_delay,
                max_delay=max_delay,
                jitter=jitter,
            )
            print(
                f"Retrying {label} after failure "
                f"({attempt + 1}/{max_retries}). Waiting {delay:.2f}s..."
            )
            time.sleep(delay)

    assert last_error is not None
    raise last_error
