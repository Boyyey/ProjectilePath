"""Geometry utilities for pixel and world coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class Point2D:
    x: float
    y: float

    def as_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)


def pixel_to_world(px: float, py: float, pixels_per_meter_x: float, pixels_per_meter_y: float) -> Point2D:
    return Point2D(x=px / pixels_per_meter_x, y=py / pixels_per_meter_y)


def world_to_pixel(x_m: float, y_m: float, pixels_per_meter_x: float, pixels_per_meter_y: float) -> Tuple[int, int]:
    return int(round(x_m * pixels_per_meter_x)), int(round(y_m * pixels_per_meter_y))


