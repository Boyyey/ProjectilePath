"""Physics predictor that fits recent samples and predicts future projectile path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Deque, List, Tuple
from collections import deque

from src.physics.kinematics import Sample2D, fit_projectile, predict_points
from src.utils.config import PhysicsConfig


@dataclass
class PredictionResult:
    params: Tuple[float, float, float, float]  # x0, vx0, y0, vy0
    points: List[Tuple[float, float]]


class PhysicsPredictor:
    def __init__(self, cfg: PhysicsConfig, history_size: int = 60) -> None:
        self.cfg = cfg
        self.samples: Deque[Sample2D] = deque(maxlen=history_size)

    def add_sample(self, t: float, x: float, y: float) -> None:
        self.samples.append(Sample2D(t, x, y))

    def predict(self, horizon_s: float = 1.5, num_points: int = 50) -> PredictionResult | None:
        if len(self.samples) < 5:
            return None
        # Use the last N samples for fitting
        recent = list(self.samples)[-min(30, len(self.samples)) :]
        x0, vx0, y0, vy0 = fit_projectile(recent, self.cfg)
        times = [i * (horizon_s / max(1, num_points - 1)) for i in range(num_points)]
        pts = predict_points(x0, vx0, y0, vy0, self.cfg.gravity_m_s2, times)
        return PredictionResult((x0, vx0, y0, vy0), pts)


