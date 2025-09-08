"""Hybrid tracking using OpenCV Tracker (CSRT/KCF) with optical-flow refinement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src.utils.config import TrackingConfig


def _create_opencv_tracker(use_csrt: bool):
    # Try modern namespace
    if use_csrt and hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    if hasattr(cv2, "TrackerKCF_create"):
        return cv2.TrackerKCF_create()
    if hasattr(cv2, "TrackerMOSSE_create"):
        return cv2.TrackerMOSSE_create()
    # Try legacy namespace (OpenCV >= 4.5)
    legacy = getattr(cv2, "legacy", None)
    if legacy is not None:
        if use_csrt and hasattr(legacy, "TrackerCSRT_create"):
            return legacy.TrackerCSRT_create()
        if hasattr(legacy, "TrackerKCF_create"):
            return legacy.TrackerKCF_create()
        if hasattr(legacy, "TrackerMOSSE_create"):
            return legacy.TrackerMOSSE_create()
    raise RuntimeError("No supported OpenCV tracker available (CSRT/KCF/MOSSE or legacy)")


@dataclass
class TrackState:
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]
    ok: bool


class HybridTracker:
    def __init__(self, cfg: TrackingConfig) -> None:
        self.cfg = cfg
        self.tracker = None
        self.prev_gray: Optional[np.ndarray] = None
        self.points_prev: Optional[np.ndarray] = None
        self.frame_count: int = 0

    def init(self, frame_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
        self.tracker = _create_opencv_tracker(self.cfg.use_csrt)
        x, y, w, h = [int(v) for v in bbox]
        self.tracker.init(frame_bgr, (x, y, w, h))
        self.prev_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        x, y, w, h = bbox
        mask = np.zeros_like(self.prev_gray)
        cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)
        self.points_prev = cv2.goodFeaturesToTrack(
            self.prev_gray,
            maxCorners=self.cfg.optical_flow_max_corners,
            qualityLevel=self.cfg.optical_flow_quality,
            minDistance=self.cfg.optical_flow_min_distance,
            mask=mask,
        )
        self.frame_count = 0

    def update(self, frame_bgr: np.ndarray) -> TrackState:
        self.frame_count += 1
        if self.tracker is None:
            return TrackState((0, 0, 0, 0), (0, 0), False)

        ok, box = self.tracker.update(frame_bgr)
        if not ok:
            return TrackState((0, 0, 0, 0), (0, 0), False)
        x, y, w, h = [int(round(v)) for v in box]
        cx, cy = int(x + w / 2), int(y + h / 2)

        # Optical flow refinement
        try:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            if self.points_prev is not None and len(self.points_prev) > 0:
                points_next, st, err = cv2.calcOpticalFlowPyrLK(
                    self.prev_gray,
                    gray,
                    self.points_prev,
                    None,
                    winSize=(self.cfg.optical_flow_win_size, self.cfg.optical_flow_win_size),
                    maxLevel=self.cfg.optical_flow_max_level,
                )
                good_new = points_next[st == 1] if points_next is not None else None
                if good_new is not None and len(good_new) > 0:
                    mean = np.mean(good_new, axis=0)
                    cx, cy = int(mean[0]), int(mean[1])
            self.prev_gray = gray
            self.points_prev = np.array([[[cx, cy]]], dtype=np.float32)
        except Exception:
            pass

        return TrackState((x, y, w, h), (cx, cy), True)


