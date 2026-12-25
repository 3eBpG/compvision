from dataclasses import dataclass
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from config import FilterConfig


@dataclass
class FilterResult:
    spherical_pcd: o3d.geometry.PointCloud
    voxel_pcd: o3d.geometry.PointCloud
    sor_pcd: o3d.geometry.PointCloud
    mls_pcd: o3d.geometry.PointCloud
    raw_count: int
    spherical_count: int
    distant_removed: int
    voxel_count: int
    sor_count: int
    outliers_removed: int


def apply_spherical_roi(
    pcd: o3d.geometry.PointCloud,
    center: tuple[float, float, float],
    max_radius_m: float,
) -> o3d.geometry.PointCloud:
    """Автоматически отсекает дальний фон (шторы, стены) за пределами досягаемости робота."""
    pts = np.asarray(pcd.points)
    if len(pts) == 0:
        return pcd
    c = np.asarray(center, dtype=np.float64)
    dist = np.linalg.norm(pts - c[None, :], axis=1)
    keep_idx = np.where((dist <= max_radius_m) & (pts[:, 2] >= -0.30))[0]
    return pcd.select_by_index(keep_idx)


def apply_mls_smoothing(pcd: o3d.geometry.PointCloud, k_neighbors: int = 15) -> o3d.geometry.PointCloud:
    """MLS-сглаживание 1-го порядка (проекция точек на локальные PCA-плоскости)."""
    pts = np.asarray(pcd.points)
    if len(pts) <= k_neighbors:
        return pcd

    tree = cKDTree(pts)
    _, indices = tree.query(pts, k=k_neighbors)
    neighbors = pts[indices]

    centroids = neighbors.mean(axis=1, keepdims=True)
    centered = neighbors - centroids
    cov = np.einsum("nki,nkj->nij", centered, centered) / k_neighbors

    _, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]

    diff = pts - centroids[:, 0, :]
    signed_dist = np.sum(diff * normals, axis=1, keepdims=True)
    smoothed_pts = pts - signed_dist * normals

    smoothed_pcd = o3d.geometry.PointCloud()
    smoothed_pcd.points = o3d.utility.Vector3dVector(smoothed_pts)
    if pcd.has_colors():
        smoothed_pcd.colors = pcd.colors
    return smoothed_pcd


def run_filtering_pipeline(
    pcd: o3d.geometry.PointCloud,
    cfg: FilterConfig,
    workspace_center: tuple[float, float, float],
    workspace_radius_m: float,
) -> FilterResult:
    """Конвейер очистки сигнала: Spherical ROI -> Voxel -> SOR -> MLS."""
    raw_count = len(pcd.points)

    # Шаг 0: Сферическая обрезка далёкого фона
    if cfg.spherical_filter_enabled:
        spherical_pcd = apply_spherical_roi(
            pcd,
            center=workspace_center,
            max_radius_m=workspace_radius_m + cfg.spherical_margin_m,
        )
    else:
        spherical_pcd = o3d.geometry.PointCloud(pcd)
    spherical_count = len(spherical_pcd.points)

    # Шаг 1: Воксельная фильтрация
    voxel_pcd = spherical_pcd.voxel_down_sample(voxel_size=cfg.voxel_size)
    voxel_count = len(voxel_pcd.points)

    # Шаг 2: Статистическое удаление выбросов (SOR)
    sor_pcd, _ = voxel_pcd.remove_statistical_outlier(
        nb_neighbors=cfg.sor_neighbors,
        std_ratio=cfg.sor_std_ratio,
    )
    sor_count = len(sor_pcd.points)

    # Шаг 3: MLS-сглаживание
    mls_pcd = apply_mls_smoothing(sor_pcd, k_neighbors=cfg.mls_neighbors)

    return FilterResult(
        spherical_pcd=spherical_pcd,
        voxel_pcd=voxel_pcd,
        sor_pcd=sor_pcd,
        mls_pcd=mls_pcd,
        raw_count=raw_count,
        spherical_count=spherical_count,
        distant_removed=raw_count - spherical_count,
        voxel_count=voxel_count,
        sor_count=sor_count,
        outliers_removed=voxel_count - sor_count,
    )
