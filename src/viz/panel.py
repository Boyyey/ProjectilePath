"""UI panel rendering: themed status bar and stat blocks."""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np


class Theme:
    BG = (30, 30, 30)
    FG = (240, 240, 240)
    ACCENT = (0, 200, 255)
    WARN = (0, 150, 255)
    OK = (0, 220, 0)


def draw_status_panel(frame: np.ndarray, stats: Dict[str, str], height: int = 80) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - height), (w, h), Theme.BG, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    x = 15
    y = h - height + 28
    for key, value in stats.items():
        label = f"{key}:"
        cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, Theme.ACCENT, 2, cv2.LINE_AA)
        cv2.putText(frame, value, (x + 90, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, Theme.FG, 2, cv2.LINE_AA)
        y += 26


