"""Retry utilities for tool functions.

Design principle (from refinement #4):
  - Retry ONLY on transient failures (network errors, 5xx API responses).
  - Fail FAST (no retry) on configuration / authentication errors.
  - All tools should use :func:`retry_on_transient` to wrap their raw
    implementation, and then wrap the retried call in a ``try/except`` that
    converts any final exception into a ``{"status": "failed", ...}`` dict
    so the agent loop never receives an unhandled exception.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, TypeVar

from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

# ---------------------------------------------------------------------------
# Exception classification
# ---------------------------------------------------------------------------

#: Exception types that represent permanent configuration / auth problems.
#: These must NOT be retried — retry would just waste time.
_FAST_FAIL_TYPES: tuple[type[BaseException], ...] = (
    FileNotFoundError,
    PermissionError,
    ValueError,
)


def is_transient_error(exc: BaseException) -> bool:
    """Return ``True`` when *exc* is likely transient and worth retrying.

    Rules
    -----
    * ``ConnectionError`` / ``TimeoutError`` — network blips.
    * Google API ``HttpError`` with HTTP 5xx status — server-side transient.
    * Anything else (auth, config, bad data) → ``False`` → fail fast.
    """
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True

    # Avoid hard dependency on googleapiclient at import time
    try:
        from googleapiclient.errors import HttpError  # type: ignore[import-untyped]

        if isinstance(exc, HttpError):
            status = int(exc.resp.status)
            return status >= 500
    except ImportError:
        pass

    # Fast-fail types are explicitly not transient
    if isinstance(exc, _FAST_FAIL_TYPES):
        return False

    return False


# ---------------------------------------------------------------------------
# Logging callback
# ---------------------------------------------------------------------------


def _before_sleep_log(retry_state: RetryCallState) -> None:
    """Log a warning before each retry sleep."""
    fn_name = getattr(retry_state.fn, "__name__", "unknown")
    attempt = retry_state.attempt_number
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    logger.warning(
        "Retrying %s (attempt %d): %s",
        fn_name,
        attempt,
        exc,
        extra={"step": fn_name, "attempt": attempt},
    )


# ---------------------------------------------------------------------------
# Public decorator factory
# ---------------------------------------------------------------------------


def retry_on_transient(
    max_attempts: int = 3,
    wait_multiplier: float = 1.0,
    wait_min: float = 1.0,
    wait_max: float = 10.0,
) -> Callable[[F], F]:
    """Decorator factory: retry the wrapped function on transient errors only.

    Non-transient errors (auth, config, bad input) are re-raised immediately
    on the first attempt — tenacity will NOT retry them.

    After *max_attempts* transient failures the final exception is re-raised
    so the caller can convert it to a failure dict.

    Args:
        max_attempts: Maximum number of call attempts (including the first).
        wait_multiplier: Exponential backoff multiplier (seconds).
        wait_min: Minimum sleep between retries (seconds).
        wait_max: Maximum sleep between retries (seconds).

    Returns:
        A decorator that wraps a callable with the retry policy.
    """

    def decorator(func: F) -> F:
        retried = retry(
            retry=retry_if_exception(is_transient_error),
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(
                multiplier=wait_multiplier,
                min=wait_min,
                max=wait_max,
            ),
            before_sleep=_before_sleep_log,
            reraise=True,
        )(func)
        return retried  # type: ignore[return-value]

    return decorator
