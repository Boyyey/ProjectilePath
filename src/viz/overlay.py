"""Visualization helpers for drawing overlays onto frames."""

from __future__ import annotations

from typing import Iterable, Tuple

import cv2
import numpy as np

from src.utils.config import VisualizationConfig


def draw_detection(frame: np.ndarray, bbox: Tuple[int, int, int, int], center: Tuple[int, int], cfg: VisualizationConfig) -> None:
    if cfg.draw_bbox:
        x, y, w, h = bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    if cfg.draw_center:
        cv2.circle(frame, center, 4, (0, 0, 255), -1)


def draw_trail(frame: np.ndarray, points: Iterable[Tuple[int, int]], color=(255, 0, 0)) -> None:
    pts = list(points)
    for i in range(1, len(pts)):
        cv2.line(frame, pts[i - 1], pts[i], color, 2)


def draw_prediction(frame: np.ndarray, points: Iterable[Tuple[int, int]], cfg: VisualizationConfig) -> None:
    for p in points:
        cv2.circle(frame, p, 2, cfg.draw_prediction_color, -1)


def draw_text(frame: np.ndarray, text: str, org=(10, 30), color=(255, 255, 255)) -> None:
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


