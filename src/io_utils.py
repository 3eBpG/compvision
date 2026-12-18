import json
from pathlib import Path
from typing import Any
import numpy as np
import open3d as o3d


def load_point_cloud(filepath: Path) -> o3d.geometry.PointCloud:
    """Загружает облако точек (.ply или .pcd)."""
    if not filepath.exists():
        raise FileNotFoundError(f"Файл не найден: {filepath}")
    pcd = o3d.io.read_point_cloud(str(filepath))
    if pcd.is_empty():
        raise ValueError(f"Облако точек пустое: {filepath}")
    return pcd


def save_point_cloud(pcd: o3d.geometry.PointCloud, filepath: Path) -> None:
    """Сохраняет облако точек, создавая папки при необходимости."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(filepath), pcd)


def save_summary_json(summary: dict[str, Any], filepath: Path) -> None:
    """Сохраняет сводные численные метрики прогона в JSON для отчёта и слайдов."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def generate_demo_scene(seed: int = 42) -> tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud]:
    """
    Генерирует тестовый скан (пол + далёкая фоновая стена + шум и условная стойка),
    чтобы пайплайн можно было тестировать и без реального .ply в data/raw/.
    """
    rng = np.random.default_rng(seed)

    # 1. Пол (4.0 x 4.0 м) с гауссовым шумом
    n_floor = 18000
    floor_pts = np.column_stack([
        rng.uniform(-2.0, 2.0, n_floor),
        rng.uniform(-2.0, 2.0, n_floor),
        rng.normal(0.0, 0.008, n_floor),
    ])

    # 2. Далёкая стена/штора (отсекается сферическим фильтром фона)
    n_wall = 4000
    wall_pts = np.column_stack([
        rng.uniform(-2.0, 2.0, n_wall),
        rng.normal(2.35, 0.02, n_wall),
        rng.uniform(0.0, 2.4, n_wall),
    ])

    # 3. Шумовые выбросы в воздухе
    outliers = rng.uniform([-1.8, -1.8, -0.1], [1.8, 1.8, 2.0], size=(450, 3))

    scene_pcd = o3d.geometry.PointCloud()
    scene_pcd.points = o3d.utility.Vector3dVector(np.vstack([floor_pts, wall_pts, outliers]))
    scene_pcd.paint_uniform_color([0.65, 0.65, 0.68])

    # 4. Условная стойка (совпадает с calibration_pose_deg = (180, 0, 45, 0))
    z_pole = np.linspace(0.0, 0.97, 350)
    pole_pts = np.column_stack([
        rng.normal(0.0, 0.010, 350),
        rng.normal(0.0, 0.010, 350),
        z_pole,
    ])
    t_boom = np.linspace(0.0, 0.80, 350)
    boom_pts = np.column_stack([
        -t_boom * np.sin(np.deg2rad(45)) + rng.normal(0.0, 0.010, 350),
        rng.normal(0.0, 0.010, 350),
        0.97 + t_boom * np.cos(np.deg2rad(45)) + rng.normal(0.0, 0.010, 350),
    ])
    stand_pcd = o3d.geometry.PointCloud()
    stand_pcd.points = o3d.utility.Vector3dVector(np.vstack([pole_pts, boom_pts]))
    stand_pcd.paint_uniform_color([0.12, 0.12, 0.15])

    return scene_pcd, stand_pcd
