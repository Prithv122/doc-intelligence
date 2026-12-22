"""Fixed-window attempt counter held in this process."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable


class Throttle:
    """At most `limit` hits per key per window.

    Memory is capped because the keys come from the network. When full, the oldest window is
    dropped, so a flood of new keys can reset a counter early; a shared store would be needed
    to close that, and to count across worker processes.
    """

    def __init__(
        self,
        limit: int,
        window_s: float = 60.0,
        max_keys: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit = limit
        self.window_s = window_s
        self.max_keys = max_keys
        self._clock = clock
        self._windows: OrderedDict[Hashable, list[float]] = OrderedDict()
        self._lock = threading.Lock()

    def hit(self, key: Hashable) -> int:
        """Count one attempt. 0 if allowed, otherwise the seconds to wait."""
        with self._lock:
            now = self._clock()
            window = self._windows.get(key)
            if window is None or now - window[0] >= self.window_s:
                self._windows.pop(key, None)
                while len(self._windows) >= self.max_keys:
                    self._windows.popitem(last=False)
                window = self._windows[key] = [now, 0]
            window[1] += 1
            if window[1] <= self.limit:
                return 0
            return max(1, math.ceil(window[0] + self.window_s - now))

    def __len__(self) -> int:
        return len(self._windows)
