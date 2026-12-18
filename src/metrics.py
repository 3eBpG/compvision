from dataclasses import dataclass
import math
import numpy as np
import open3d as o3d

from config import PlaneSegmentationConfig
from src.planes import segment_scene_planes


@dataclass
class AccuracyReport:
    floor_rmse_raw_mm: float
    floor_rmse_filtered_mm: float
    rmse_improvement_pct: float
    stand_scanned_height_m: float | None
    stand_height_error_mm: float | None
    stand_height_error_pct: float | None


def compute_adaptive_safety_margin(
    floor_rmse_m: float,
    voxel_size_m: float,
    sigma_multiplier: float = 3.0,
    fallback_voxels: int = 1,
) -> tuple[int, float]:
    """
    Вычисляет адаптивный запас безопасности в вокселях по измеренному шуму пола (3 * RMSE).
    Возвращает (margin_voxels, uncertainty_radius_m).
    """
    if floor_rmse_m <= 0.0:
        return fallback_voxels, fallback_voxels * voxel_size_m
    uncertainty_radius_m = sigma_multiplier * floor_rmse_m
    margin_voxels = max(1, int(math.ceil(uncertainty_radius_m / voxel_size_m)))
    return margin_voxels, uncertainty_radius_m


def evaluate_reconstruction_accuracy(
    raw_spherical_pcd: o3d.geometry.PointCloud,
    filtered_floor_rmse_m: float,
    stand_pcd: o3d.geometry.PointCloud | None,
    measured_stand_height_m: float,
    plane_cfg: PlaneSegmentationConfig,
) -> AccuracyReport:
    """Сравнивает RMSE плоскости пола до и после фильтрации и оценивает масштаб стойки."""
    raw_plane_cfg = PlaneSegmentationConfig(
        enabled=True,
        distance_threshold=max(0.03, plane_cfg.distance_threshold),
        ransac_n=plane_cfg.ransac_n,
        num_iterations=1000,
        min_floor_points=plane_cfg.min_floor_points,
        max_planes=2,
        horizontal_angle_deg=plane_cfg.horizontal_angle_deg,
        extract_elevated_support_planes=False,
    )
    raw_seg = segment_scene_planes(raw_spherical_pcd, raw_plane_cfg)

    rmse_raw_mm = raw_seg.floor_rmse_m * 1000.0
    rmse_flt_mm = filtered_floor_rmse_m * 1000.0
    improvement = ((rmse_raw_mm - rmse_flt_mm) / rmse_raw_mm * 100.0) if rmse_raw_mm > 0 else 0.0

    scanned_h = None
    err_mm = None
    err_pct = None

    if stand_pcd is not None and not stand_pcd.is_empty():
        pts = np.asarray(stand_pcd.points)
        scanned_h = float(pts[:, 2].max() - pts[:, 2].min())
        err_mm = abs(scanned_h - measured_stand_height_m) * 1000.0
        err_pct = abs(scanned_h - measured_stand_height_m) / measured_stand_height_m * 100.0

    return AccuracyReport(
        floor_rmse_raw_mm=rmse_raw_mm,
        floor_rmse_filtered_mm=rmse_flt_mm,
        rmse_improvement_pct=improvement,
        stand_scanned_height_m=scanned_h,
        stand_height_error_mm=err_mm,
        stand_height_error_pct=err_pct,
    )
