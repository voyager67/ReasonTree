"""Cooperative cancellation primitives for long-running ReasonTree searches."""

from __future__ import annotations

import threading


class SearchCancelled(Exception):
    """Raised internally when a caller requests cooperative search cancellation."""


class CancellationToken:
    """Thread-safe cancellation signal shared by callers, engines and capable providers.

    Cancellation is cooperative. The engine checks the token between search operations.
    A provider that accepts ``cancellation_token`` may additionally stop an in-flight
    inference call. Providers that do not implement that optional extension finish their
    current request subject to their own timeout, after which the engine stops safely.
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._reason = "Cancellation requested by caller."

    def cancel(self, reason: str = "Cancellation requested by caller.") -> None:
        with self._lock:
            self._reason = str(reason).strip()[:500] or "Cancellation requested by caller."
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for cancellation; returns True when cancellation was requested."""
        return self._event.wait(timeout)

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise SearchCancelled(self.reason)
