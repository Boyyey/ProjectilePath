"""Signal processing helpers: moving averages, exponential smoothing, and outlier removal."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple
import math


class MovingAverage:
    def __init__(self, window_size: int) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be > 0")
        self.values: deque[float] = deque(maxlen=window_size)

    def update(self, value: float) -> float:
        self.values.append(value)
        return self.value

    @property
    def value(self) -> float:
        if not self.values:
            return 0.0
        return sum(self.values) / len(self.values)


class ExpSmoothing:
    def __init__(self, alpha: float) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self._state: Optional[float] = None

    def update(self, value: float) -> float:
        if self._state is None:
            self._state = value
        else:
            self._state = self.alpha * value + (1 - self.alpha) * self._state
        return self._state

    @property
    def value(self) -> float:
        return 0.0 if self._state is None else self._state


def remove_outliers_sigma(values: Iterable[float], sigma: float = 3.0) -> List[float]:
    data = list(values)
    if not data:
        return data
    mean = sum(data) / len(data)
    variance = sum((x - mean) ** 2 for x in data) / max(1, len(data) - 1)
    std = math.sqrt(variance)
    if std == 0.0:
        return data
    return [x for x in data if abs(x - mean) <= sigma * std]


@dataclass
class RingBuffer:
    capacity: int

    def __post_init__(self) -> None:
        self._buf: deque = deque(maxlen=self.capacity)

    def append(self, item) -> None:
        self._buf.append(item)

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self._buf)

    def __iter__(self):  # pragma: no cover - trivial
        return iter(self._buf)

    def items(self) -> Tuple:
        return tuple(self._buf)


