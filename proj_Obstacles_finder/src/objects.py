from dataclasses import dataclass
import numpy as np
import open3d as o3d

from config import ObjectDetectionConfig


@dataclass
class DetectedObject:
    obj_id: int
    category: str                      # "obstacle" или "target"
    pcd: o3d.geometry.PointCloud
    obb: o3d.geometry.OrientedBoundingBox
    center: np.ndarray                 # (3,)
    extent: np.ndarray                 # (3,) габариты OBB


@dataclass
class ObjectDetectionResult:
    obstacles: list[DetectedObject]
    targets: list[DetectedObject]
    obstacles_pcd: o3d.geometry.PointCloud


def _safe_oriented_bbox(pcd: o3d.geometry.PointCloud) -> o3d.geometry.OrientedBoundingBox:
    """Строит OBB с защитой от вырожденных (почти плоских) кластеров."""
    try:
        return pcd.get_oriented_bounding_box()
    except RuntimeError:
        aabb = pcd.get_axis_aligned_bounding_box()
        return o3d.geometry.OrientedBoundingBox.create_from_axis_aligned_bounding_box(aabb)


def detect_and_classify_objects(
    non_support_pcd: o3d.geometry.PointCloud,
    cfg: ObjectDetectionConfig,
) -> ObjectDetectionResult:
    """
    Выделяет отдельные объекты над опорными плоскостями через DBSCAN
    и классифицирует их по габаритам OBB на крупные препятствия и объёмные цели захвата.
    """
    if not cfg.enabled or non_support_pcd.is_empty():
        return ObjectDetectionResult(
            obstacles=[],
            targets=[],
            obstacles_pcd=o3d.geometry.PointCloud(non_support_pcd),
        )

    labels = np.asarray(
        non_support_pcd.cluster_dbscan(
            eps=cfg.dbscan_eps,
            min_points=cfg.dbscan_min_points,
            print_progress=False,
        )
    )

    obstacles: list[DetectedObject] = []
    targets: list[DetectedObject] = []
    obj_counter = 1

    for label in sorted(set(labels)):
        if label == -1:
            continue  # Шумовые точки

        idx = np.where(labels == label)[0]
        cluster_pcd = non_support_pcd.select_by_index(idx)
        obb = _safe_oriented_bbox(cluster_pcd)
        extent = np.asarray(obb.extent, dtype=np.float64)

        max_dim = float(extent.max())
        min_dim = float(extent.min())
        if max_dim < cfg.min_object_extent_m:
            continue

        # Цель должна влезать в схват И быть объёмным 3D-предметом (не плоским обрезком стены/стола)
        is_target = (max_dim <= cfg.max_graspable_extent_m) and (min_dim >= cfg.min_target_thickness_m)
        category = "target" if is_target else "obstacle"

        det = DetectedObject(
            obj_id=obj_counter,
            category=category,
            pcd=cluster_pcd,
            obb=obb,
            center=np.asarray(obb.center, dtype=np.float64),
            extent=extent,
        )
        obj_counter += 1

        if category == "target":
            targets.append(det)
        else:
            obstacles.append(det)

    obstacles_pcd = o3d.geometry.PointCloud()
    for obs in obstacles:
        obstacles_pcd += obs.pcd

    return ObjectDetectionResult(
        obstacles=obstacles,
        targets=targets,
        obstacles_pcd=obstacles_pcd,
    )
