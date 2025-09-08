"""Object detection primitives: color-based blob detection and detector stubs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src.utils.config import DetectionConfig


@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    center: Tuple[int, int]
    area: float


class ColorBlobDetector:
    def __init__(self, config: DetectionConfig) -> None:
        self.cfg = config

    def detect(self, frame_bgr: np.ndarray) -> Optional[Detection]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        lower = np.array([self.cfg.hsv_lower_h, self.cfg.hsv_lower_s, self.cfg.hsv_lower_v], dtype=np.uint8)
        upper = np.array([self.cfg.hsv_upper_h, self.cfg.hsv_upper_s, self.cfg.hsv_upper_v], dtype=np.uint8)

        mask = cv2.inRange(hsv, lower, upper)
        if self.cfg.use_median_blur:
            mask = cv2.medianBlur(mask, self.cfg.median_ksize)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.cfg.morph_kernel, self.cfg.morph_kernel))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        # pick largest blob
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area < self.cfg.min_contour_area:
            return None
        x, y, w, h = cv2.boundingRect(contour)
        cx, cy = int(x + w / 2), int(y + h / 2)
        return Detection(bbox=(x, y, w, h), center=(cx, cy), area=area)

    def debug_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        lower = np.array([self.cfg.hsv_lower_h, self.cfg.hsv_lower_s, self.cfg.hsv_lower_v], dtype=np.uint8)
        upper = np.array([self.cfg.hsv_upper_h, self.cfg.hsv_upper_s, self.cfg.hsv_upper_v], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        if self.cfg.use_median_blur:
            mask = cv2.medianBlur(mask, self.cfg.median_ksize)
        return mask


class YoloDetector:
    """Stub for a YOLO-based detector. To be implemented later."""

    def __init__(self) -> None:
        pass

    def detect(self, frame_bgr: np.ndarray) -> Optional[Detection]:  # pragma: no cover - stub
        return None


