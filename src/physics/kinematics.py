"""Kinematics helpers: velocity, acceleration, and projectile prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from src.utils.filters import remove_outliers_sigma
from src.utils.config import PhysicsConfig


@dataclass
class Sample2D:
    t: float
    x: float
    y: float


def finite_diff(values: List[float], dt: float) -> List[float]:
    if len(values) < 2:
        return []
    return [(values[i] - values[i - 1]) / dt for i in range(1, len(values))]


def fit_projectile(samples: List[Sample2D], cfg: PhysicsConfig) -> Tuple[float, float, float, float]:
    """Fit x(t) and y(t) to projectile model.

    Returns (x0, vx0, y0, vy0).
    """
    if len(samples) < 3:
        raise ValueError("Need at least 3 samples to fit")
    t = np.array([s.t for s in samples])
    x = np.array([s.x for s in samples])
    y = np.array([s.y for s in samples])

    # Linear fit for x(t) = x0 + vx0 * t
    A_x = np.vstack([np.ones_like(t), t]).T
    vx_sol, _, _, _ = np.linalg.lstsq(A_x, x, rcond=None)
    x0, vx0 = float(vx_sol[0]), float(vx_sol[1])

    # Quadratic fit for y(t) = y0 + vy0 * t + 0.5 * g * t^2
    A_y = np.vstack([np.ones_like(t), t, 0.5 * (t ** 2)]).T
    y_sol, _, _, _ = np.linalg.lstsq(A_y, y, rcond=None)
    y0, vy0, g_half = float(y_sol[0]), float(y_sol[1]), float(y_sol[2])
    # Optionally constrain gravity close to cfg.gravity_m_s2
    _ = g_half  # currently unused; we trust cfg.gravity_m_s2 for prediction

    return x0, vx0, y0, vy0


def predict_points(x0: float, vx0: float, y0: float, vy0: float, g: float, times: List[float]) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for t in times:
        x_t = x0 + vx0 * t
        y_t = y0 + vy0 * t + 0.5 * g * (t ** 2)
        pts.append((x_t, y_t))
    return pts


