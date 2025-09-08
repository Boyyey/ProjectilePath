"""Timing utilities: FPS counter and monotonic timers."""

from __future__ import annotations

import time
from collections import deque


def monotonic_time_s() -> float:
    return time.perf_counter()


class FpsCounter:
    def __init__(self, window_size: int = 60) -> None:
        self.timestamps: deque[float] = deque(maxlen=window_size)

    def tick(self) -> float:
        now = monotonic_time_s()
        self.timestamps.append(now)
        return self.fps()

    def fps(self) -> float:
        if len(self.timestamps) < 2:
            return 0.0
        duration = self.timestamps[-1] - self.timestamps[0]
        if duration <= 0:
            return 0.0
        return (len(self.timestamps) - 1) / duration


