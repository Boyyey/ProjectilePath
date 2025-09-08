"""Interactive pixel-to-meter calibration utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2

from src.utils.config import CalibrationConfig


@dataclass
class CalibrationState:
    pixels_per_meter_x: float
    pixels_per_meter_y: float
    active: bool = False


class Calibrator:
    def __init__(self, cfg: CalibrationConfig) -> None:
        self.cfg = cfg
        self.state = CalibrationState(
            pixels_per_meter_x=cfg.pixels_per_meter_x,
            pixels_per_meter_y=cfg.pixels_per_meter_y,
            active=False,
        )
        self._clicks: list[Tuple[int, int]] = []
        self._known_distance_m: Optional[float] = None

    def start(self, known_distance_m: float) -> None:
        self._clicks.clear()
        self._known_distance_m = known_distance_m
        self.state.active = True

    def handle_click(self, x: int, y: int) -> None:
        if not self.state.active:
            return
        self._clicks.append((x, y))
        if len(self._clicks) >= 2 and self._known_distance_m:
            (x1, y1), (x2, y2) = self._clicks[:2]
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            # If we assume camera is approximately parallel to ground plane, use X and Y independently
            if dx > 0:
                self.state.pixels_per_meter_x = dx / self._known_distance_m
            if dy > 0:
                self.state.pixels_per_meter_y = dy / self._known_distance_m
            self.state.active = False

    def annotate(self, frame, color=(0, 255, 255)) -> None:
        if self.state.active:
            cv2.putText(frame, "Calibration: click 2 points of known distance, press ESC to cancel", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
            for p in self._clicks:
                cv2.circle(frame, p, 5, color, -1)


