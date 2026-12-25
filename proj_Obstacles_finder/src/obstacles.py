import numpy as np
import open3d as o3d

from config import VirtualSceneConfig


def inject_virtual_objects(
    base_pcd: o3d.geometry.PointCloud,
    cfg: VirtualSceneConfig,
    seed: int = 42,
) -> o3d.geometry.PointCloud:
    """
    Подмешивает виртуальные объекты (коробки, стол, мелкие цели) в сырое облако
    ДО этапа фильтрации и сегментации — без каких-либо меток (слепой тест).
    """
    objects = cfg.get_objects()
    if not objects:
        return base_pcd

    rng = np.random.default_rng(seed)
    extra_clouds: list[o3d.geometry.PointCloud] = []

    for origin, size, n_points in objects:
        mesh = o3d.geometry.TriangleMesh.create_box(
            width=size[0], height=size[1], depth=size[2]
        )
        mesh.translate(origin)

        obj_pcd = mesh.sample_points_uniformly(number_of_points=n_points)
        pts = np.asarray(obj_pcd.points)
        pts += rng.normal(0.0, cfg.noise_std_m, pts.shape)
        obj_pcd.points = o3d.utility.Vector3dVector(pts)

        if base_pcd.has_colors():
            obj_pcd.paint_uniform_color([0.75, 0.58, 0.40])
        extra_clouds.append(obj_pcd)

    if cfg.outlier_count > 0:
        all_pts = np.vstack([np.asarray(c.points) for c in extra_clouds])
        low = all_pts.min(axis=0) - 0.15
        high = all_pts.max(axis=0) + 0.15

        outliers_pcd = o3d.geometry.PointCloud()
        outliers_pcd.points = o3d.utility.Vector3dVector(
            rng.uniform(low, high, size=(cfg.outlier_count, 3))
        )
        if base_pcd.has_colors():
            outliers_pcd.paint_uniform_color([0.7, 0.7, 0.7])
        extra_clouds.append(outliers_pcd)

    combined = o3d.geometry.PointCloud(base_pcd)
    for cloud in extra_clouds:
        combined += cloud
    return combined
