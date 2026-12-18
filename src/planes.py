from dataclasses import dataclass
import numpy as np
import open3d as o3d

from config import PlaneSegmentationConfig


@dataclass
class PlaneSegment:
    """Описание найденной плоскости (нормаль ориентирована вверх для горизонтальных)."""
    normal: np.ndarray        # Единичная нормаль (3,)
    d: float                  # ax + by + cz + d = 0
    indices: np.ndarray       # Индексы точек в исходном облаке
    rms: float                # RMSE точек относительно плоскости (м)
    centroid: np.ndarray      # Центр масс плоскости (3,)
    is_horizontal: bool
    role: str = "other"       # "floor", "elevated_support", "other"

    @property
    def equation(self) -> np.ndarray:
        return np.array([self.normal[0], self.normal[1], self.normal[2], self.d], dtype=np.float64)


@dataclass
class PlaneSegmentationResult:
    planes: list[PlaneSegment]
    floor_plane: PlaneSegment | None
    elevated_planes: list[PlaneSegment]
    floor_rmse_m: float
    floor_pcd: o3d.geometry.PointCloud
    elevated_planes_pcd: o3d.geometry.PointCloud   # Столешницы: идут в Occupancy, но убираются перед DBSCAN
    non_support_pcd: o3d.geometry.PointCloud       # Точки объектов над полом и столешницами


def fit_plane_svd(points: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Точная аппроксимация плоскости методом PCA/SVD и расчёт RMSE (из plane_benchmark.py)."""
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    norm_len = float(np.linalg.norm(normal))
    normal = normal / norm_len if norm_len > 0 else np.array([0.0, 0.0, 1.0])
    d = -float(np.dot(normal, centroid))
    dists = np.abs(points @ normal + d)
    rms = float(np.sqrt(np.mean(dists ** 2)))
    return normal, d, rms, centroid


def _planes_are_duplicate(p1: PlaneSegment, p2: PlaneSegment, angle_deg: float, dist_m: float) -> bool:
    cos_val = float(np.clip(abs(np.dot(p1.normal, p2.normal)), 0.0, 1.0))
    angle = float(np.degrees(np.arccos(cos_val)))
    if angle > angle_deg:
        return False
    d_c = abs(float(np.dot(p1.normal, p2.centroid) + p1.d))
    return d_c <= dist_m


def segment_scene_planes(
    pcd: o3d.geometry.PointCloud,
    cfg: PlaneSegmentationConfig,
) -> PlaneSegmentationResult:
    """
    Последовательный RANSAC + SVD с разделением на:
      - floor_plane (пол: аналитическая проверка коллизий + измерение шума RMSE),
      - elevated_planes (столешницы: попадают в OccupancyGrid, но вычитаются перед DBSCAN,
        чтобы предметы на столе отделились от столешницы),
      - non_support_pcd (оставшиеся над полом объекты и препятствия).
    """
    empty = o3d.geometry.PointCloud()
    all_points = np.asarray(pcd.points)

    if not cfg.enabled or len(all_points) < cfg.min_floor_points:
        return PlaneSegmentationResult(
            planes=[],
            floor_plane=None,
            elevated_planes=[],
            floor_rmse_m=0.0,
            floor_pcd=empty,
            elevated_planes_pcd=empty,
            non_support_pcd=o3d.geometry.PointCloud(pcd),
        )

    cos_horiz = float(np.cos(np.deg2rad(cfg.horizontal_angle_deg)))
    remaining_idx = np.arange(len(all_points))
    raw_planes: list[PlaneSegment] = []

    for _ in range(cfg.max_planes):
        if len(remaining_idx) < cfg.min_floor_points:
            break

        sub_pcd = pcd.select_by_index(remaining_idx)
        _, local_inliers = sub_pcd.segment_plane(
            distance_threshold=cfg.distance_threshold,
            ransac_n=cfg.ransac_n,
            num_iterations=cfg.num_iterations,
        )
        if len(local_inliers) < cfg.min_floor_points:
            break

        local_inliers = np.asarray(local_inliers, dtype=int)
        global_inliers = remaining_idx[local_inliers]
        normal, d, rms, centroid = fit_plane_svd(all_points[global_inliers])

        is_horiz = abs(float(normal[2])) >= cos_horiz
        if is_horiz and normal[2] < 0:
            normal = -normal
            d = -d

        raw_planes.append(
            PlaneSegment(
                normal=normal,
                d=d,
                indices=global_inliers,
                rms=rms,
                centroid=centroid,
                is_horizontal=is_horiz,
            )
        )

        mask = np.ones(len(remaining_idx), dtype=bool)
        mask[local_inliers] = False
        remaining_idx = remaining_idx[mask]

    # Объединение дублей плоскостей
    merged_planes: list[PlaneSegment] = []
    for seg in raw_planes:
        merged = False
        for i, existing in enumerate(merged_planes):
            if _planes_are_duplicate(existing, seg, cfg.dedup_angle_deg, cfg.dedup_dist_m):
                comb_idx = np.unique(np.concatenate([existing.indices, seg.indices]))
                normal, d, rms, centroid = fit_plane_svd(all_points[comb_idx])
                is_horiz = abs(float(normal[2])) >= cos_horiz
                if is_horiz and normal[2] < 0:
                    normal = -normal
                    d = -d
                merged_planes[i] = PlaneSegment(
                    normal=normal,
                    d=d,
                    indices=comb_idx,
                    rms=rms,
                    centroid=centroid,
                    is_horizontal=is_horiz,
                )
                merged = True
                break
        if not merged:
            merged_planes.append(seg)

    # 1. Выбираем пол: самая нижняя из крупных горизонтальных плоскостей
    horiz_planes = [p for p in merged_planes if p.is_horizontal and len(p.indices) >= cfg.min_floor_points]
    floor_plane: PlaneSegment | None = None
    if horiz_planes:
        floor_plane = min(horiz_planes, key=lambda p: float(p.centroid[2]))
        floor_plane.role = "floor"

    # 2. Выбираем приподнятые горизонтальные опорные плоскости (столешницы)
    elevated_planes: list[PlaneSegment] = []
    if floor_plane is not None and cfg.extract_elevated_support_planes:
        for p in horiz_planes:
            if p is floor_plane:
                continue
            height_above_floor = float(np.dot(floor_plane.normal, p.centroid) + floor_plane.d)
            if height_above_floor >= 0.15 and len(p.indices) >= cfg.min_elevated_plane_points:
                p.role = "elevated_support"
                elevated_planes.append(p)

    # 3. Собираем облака точек по ролям
    support_mask = np.zeros(len(all_points), dtype=bool)
    if floor_plane is not None:
        support_mask[floor_plane.indices] = True
        floor_pcd = pcd.select_by_index(floor_plane.indices)
        floor_rmse_m = floor_plane.rms
    else:
        floor_pcd = empty
        floor_rmse_m = 0.0

    # Для столешниц захватываем всю толщину плиты в её XY-габаритах, чтобы предметы сверху чисто отрывались
    elev_mask = np.zeros(len(all_points), dtype=bool)
    for ep in elevated_planes:
        elev_mask[ep.indices] = True
        ep_pts = all_points[ep.indices]
        xy_min = ep_pts[:, :2].min(axis=0) - 0.05
        xy_max = ep_pts[:, :2].max(axis=0) + 0.05
        in_xy = (
            (all_points[:, 0] >= xy_min[0]) & (all_points[:, 0] <= xy_max[0])
            & (all_points[:, 1] >= xy_min[1]) & (all_points[:, 1] <= xy_max[1])
        )
        signed_d = all_points @ ep.normal + ep.d
        # Захватываем саму плиту (вниз чуть шире, вверх ровно по верху плиты)
        in_slab = in_xy & (signed_d >= -2.2 * cfg.distance_threshold) & (signed_d <= 1.35 * cfg.distance_threshold)
        elev_mask |= in_slab

    elev_mask &= ~support_mask
    support_mask |= elev_mask
    elev_indices = np.where(elev_mask)[0]
    elevated_planes_pcd = pcd.select_by_index(elev_indices) if len(elev_indices) > 0 else empty

    non_support_idx = np.where(~support_mask)[0]
    if floor_plane is not None and len(non_support_idx) > 0:
        heights = all_points[non_support_idx] @ floor_plane.normal + floor_plane.d
        non_support_idx = non_support_idx[heights > 0.005]

    non_support_pcd = pcd.select_by_index(non_support_idx) if len(non_support_idx) > 0 else empty

    return PlaneSegmentationResult(
        planes=merged_planes,
        floor_plane=floor_plane,
        elevated_planes=elevated_planes,
        floor_rmse_m=floor_rmse_m,
        floor_pcd=floor_pcd,
        elevated_planes_pcd=elevated_planes_pcd,
        non_support_pcd=non_support_pcd,
    )
