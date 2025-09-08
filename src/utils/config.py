"""
Configuration values and helper accessors for the ProjectilePath application.

This module centralizes all tunable parameters for detection, tracking, physics,
and visualization. Values can be adjusted at runtime by passing overrides to
`load_config` or by environment variables in future iterations.
"""

from dataclasses import dataclass, field


@dataclass
class CameraConfig:
    camera_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30


@dataclass
class DetectionConfig:
    # HSV color thresholds for simple color-based detection
    hsv_lower_h: int = 20
    hsv_lower_s: int = 80
    hsv_lower_v: int = 80
    hsv_upper_h: int = 35
    hsv_upper_s: int = 255
    hsv_upper_v: int = 255
    min_contour_area: int = 60
    morph_kernel: int = 5
    use_median_blur: bool = True
    median_ksize: int = 3


@dataclass
class TrackingConfig:
    use_csrt: bool = True
    reinit_every_n_frames: int = 10
    optical_flow_win_size: int = 21
    optical_flow_max_level: int = 3
    optical_flow_max_corners: int = 60
    optical_flow_quality: float = 0.03
    optical_flow_min_distance: int = 7


@dataclass
class CalibrationConfig:
    # pixels per meter calibration; temporary default until calibrated
    pixels_per_meter_x: float = 400.0
    pixels_per_meter_y: float = 400.0
    assume_camera_parallel: bool = True


@dataclass
class PhysicsConfig:
    gravity_m_s2: float = -9.80665
    smoothing_window: int = 5
    outlier_sigma_threshold: float = 3.0


@dataclass
class VisualizationConfig:
    draw_bbox: bool = True
    draw_center: bool = True
    draw_trail_length: int = 64
    draw_predicted_points: int = 50
    draw_prediction_color: tuple[int, int, int] = (0, 255, 255)
    draw_text_color: tuple[int, int, int] = (255, 255, 255)


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    viz: VisualizationConfig = field(default_factory=VisualizationConfig)


def load_config() -> AppConfig:
    """Return default application configuration.

    In future iterations, this can load from a file or environment.
    """
    return AppConfig()


