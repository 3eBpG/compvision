import numpy as np
import open3d as o3d
from scipy.ndimage import binary_dilation

from config import OccupancyConfig
from src.planes import PlaneSegment


class OccupancyGrid:
    """
    Трехмерная воксельная карта занятости (препятствия + столешницы)
    с аналитической проверкой опорной плоскости пола и методом расширения запаса.
    """

    def __init__(
        self,
        pcd: o3d.geometry.PointCloud,
        cfg: OccupancyConfig,
        floor_plane: PlaneSegment | None = None,
        floor_clearance_m: float = 0.025,
        safety_margin_voxels: int = 0,
    ) -> None:
        self.cfg = cfg
        self.voxel_size = cfg.voxel_size
        self.floor_plane = floor_plane
        self.floor_clearance_m = floor_clearance_m
        self.safety_margin_voxels = safety_margin_voxels
        self._source_pcd = pcd

        pts = np.asarray(pcd.points)
        if len(pts) == 0:
            self.is_empty = True
            self.min_bound = np.zeros(3)
            self.grid = np.zeros((1, 1, 1), dtype=bool)
            return

        self.is_empty = False
        margin = self.voxel_size * (safety_margin_voxels + 2)
        self.min_bound = pts.min(axis=0) - margin
        max_bound = pts.max(axis=0) + margin

        grid_shape = np.ceil((max_bound - self.min_bound) / self.voxel_size).astype(int) + 1
        self.grid = np.zeros(grid_shape, dtype=bool)

        indices = self._points_to_indices(pts)
        self.grid[indices[:, 0], indices[:, 1], indices[:, 2]] = True

        if safety_margin_voxels > 0:
            self.grid = binary_dilation(self.grid, iterations=safety_margin_voxels)

    def with_safety_margin(self, margin_voxels: int) -> "OccupancyGrid":
        """Создаёт расширенную копию карты занятости с запасом на погрешность сенсора."""
        return OccupancyGrid(
            pcd=self._source_pcd,
            cfg=self.cfg,
            floor_plane=self.floor_plane,
            floor_clearance_m=self.floor_clearance_m,
            safety_margin_voxels=margin_voxels,
        )

    def _points_to_indices(self, points: np.ndarray) -> np.ndarray:
        return np.floor((points - self.min_bound) / self.voxel_size).astype(np.int32)

    @property
    def occupied_voxel_count(self) -> int:
        return int(self.grid.sum())

    def check_points_occupied(self, points: np.ndarray) -> np.ndarray:
        """
        Векторизованная проверка массива точек (N, 3):
        True = попадание в занятый воксель препятствия ИЛИ пробитие плоскости пола.
        """
        occupied = np.zeros(len(points), dtype=bool)

        # 1. Аналитическая проверка пола
        if self.floor_plane is not None:
            heights = points @ self.floor_plane.normal + self.floor_plane.d
            occupied |= heights < self.floor_clearance_m
        else:
            occupied |= points[:, 2] < self.floor_clearance_m

        # 2. Воксельная проверка препятствий и столешниц
        if not self.is_empty:
            idx = self._points_to_indices(points)
            shape = np.array(self.grid.shape)
            in_bounds = np.all((idx >= 0) & (idx < shape), axis=1)
            valid_idx = idx[in_bounds]
            if len(valid_idx) > 0:
                occupied[in_bounds] |= self.grid[valid_idx[:, 0], valid_idx[:, 1], valid_idx[:, 2]]

        return occupied

    def to_open3d_voxel_grid(self) -> o3d.geometry.VoxelGrid | None:
        """Возвращает объект Open3D VoxelGrid для визуализации."""
        if self.is_empty:
            return None
        colored = o3d.geometry.PointCloud(self._source_pcd)
        colored.paint_uniform_color([0.20, 0.48, 0.86])
        return o3d.geometry.VoxelGrid.create_from_point_cloud(
            colored, voxel_size=self.voxel_size
        )
