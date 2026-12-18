"""Thread-safe cooperative task cancellation token."""

from __future__ import annotations

import threading


class TaskCancelledError(Exception):
    """Raised when an analysis or export task is cancelled by the user."""


class CancellationToken:
    """Thread-safe cancellation flag shared between UI and background worker threads."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise TaskCancelledError("任务已被用户取消。")
