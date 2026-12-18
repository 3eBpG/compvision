from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

from config import VisualizationConfig
from src.metrics import AccuracyReport
from src.objects import ObjectDetectionResult
from src.occupancy import OccupancyGrid
from src.planes import PlaneSegmentationResult
from src.reachability import JointTuple, ReachabilityResult


STATUS_COLORS_RGB = {
    "SAFE": [0.06, 0.78, 0.32],
    "RISKY": [0.98, 0.65, 0.05],
    "UNREACHABLE": [0.90, 0.16, 0.16],
}

STATUS_COLORS_HEX = {
    "SAFE": "#10b981",
    "RISKY": "#f59e0b",
    "UNREACHABLE": "#ef4444",
}


def _create_cylinder_between(
    p_start: np.ndarray,
    p_end: np.ndarray,
    radius: float,
    color: list[float],
) -> o3d.geometry.TriangleMesh | None:
    """Строит 3D-цилиндр между двумя точками (выглядит чётче тонких линий на HiDPI)."""
    vec = p_end - p_start
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return None

    cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=length, resolution=14)
    z_axis = np.array([0.0, 0.0, 1.0])
    direction = vec / length
    cross = np.cross(z_axis, direction)
    dot = float(np.clip(np.dot(z_axis, direction), -1.0, 1.0))

    if np.linalg.norm(cross) < 1e-6:
        if dot < 0:
            rot = np.diag([1.0, -1.0, -1.0])
            cyl.rotate(rot, center=(0.0, 0.0, 0.0))
    else:
        axis = cross / np.linalg.norm(cross)
        angle = float(np.arccos(dot))
        rot = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * angle)
        cyl.rotate(rot, center=(0.0, 0.0, 0.0))

    cyl.translate((p_start + p_end) * 0.5)
    cyl.paint_uniform_color(color)
    cyl.compute_vertex_normals()
    return cyl


def create_arm_geometry(
    joints: JointTuple,
    color: list[float],
    link_radius: float = 0.012,
) -> list[o3d.geometry.Geometry]:
    """Строит наглядный 3D-скелет 3-звенного манипулятора (3 звена + 4 шарнира)."""
    p0, p1, p2, p3 = joints
    geoms: list[o3d.geometry.Geometry] = []

    # Звенья p0->p1 (нижнее плечо чуть толще), p1->p2, p2->p3
    radii = (link_radius * 1.25, link_radius, link_radius * 0.85)
    for a, b, rad in zip((p0, p1, p2), (p1, p2, p3), radii):
        cyl = _create_cylinder_between(a, b, radius=rad, color=color)
        if cyl is not None:
            geoms.append(cyl)

    # Шарниры и схват
    for idx, pt in enumerate((p0, p1, p2, p3)):
        r = 0.022 if idx < 3 else 0.026
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=r)
        sphere.translate(pt)
        sphere.paint_uniform_color([0.15, 0.15, 0.18] if idx < 3 else color)
        sphere.compute_vertex_normals()
        geoms.append(sphere)

    return geoms


def _subsample_points(pts: np.ndarray, max_points: int) -> np.ndarray:
    if len(pts) <= max_points:
        return pts
    step = max(1, len(pts) // max_points)
    return pts[::step]


def show_3d_scene(
    plane_res: PlaneSegmentationResult,
    obj_res: ObjectDetectionResult,
    nominal_occ: OccupancyGrid,
    reach: ReachabilityResult,
    vis_cfg: VisualizationConfig,
    stand_pcd: o3d.geometry.PointCloud | None = None,
    calibration_joints: JointTuple | None = None,
) -> None:
    """
    Чистая интерактивная 3D-визуализация:
      - пол + синие воксели препятствий и столешниц;
      - OBB-рамки препятствий (синие) и целей (зелёный / жёлтый / красный);
      - 3D-скелеты 3-звенной руки, тянущейся к каждой достижимой цели;
      - опционально: фиолетовый скелет калибровки (--calibrate) и облако светофора (--show-cloud).
    """
    geometries: list[o3d.geometry.Geometry] = [
        o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.35)
    ]

    # 1. Пол (приглушённый светло-серый)
    if not plane_res.floor_pcd.is_empty():
        floor_vis = o3d.geometry.PointCloud(plane_res.floor_pcd)
        floor_vis.paint_uniform_color([0.80, 0.80, 0.82])
        geometries.append(floor_vis)

    # 2. Воксельная карта препятствий и столешниц (синие кубики)
    vg = nominal_occ.to_open3d_voxel_grid()
    if vg is not None:
        geometries.append(vg)

    # 3. Каркасы OBB вокруг крупных препятствий
    for obs in obj_res.obstacles:
        lines = o3d.geometry.LineSet.create_from_oriented_bounding_box(obs.obb)
        lines.paint_uniform_color([0.08, 0.28, 0.72])
        geometries.append(lines)

    # 4. Цели (рамка + маленькая точка центра + живой 3D-скелет руки для захвата)
    for assess in reach.target_assessments:
        color = STATUS_COLORS_RGB[assess.status]
        lines = o3d.geometry.LineSet.create_from_oriented_bounding_box(assess.target.obb)
        lines.paint_uniform_color(color)
        geometries.append(lines)

        dot = o3d.geometry.TriangleMesh.create_sphere(radius=0.018)
        dot.translate(assess.target.center)
        dot.paint_uniform_color(color)
        dot.compute_vertex_normals()
        geometries.append(dot)

        if assess.best_joints is not None:
            geometries.extend(create_arm_geometry(assess.best_joints, color=color))

    # 5. Опциональное облако рабочей зоны (выключено по умолчанию, включается --show-cloud)
    if vis_cfg.show_workspace_cloud:
        for pts, col in (
            (reach.safe_points, [0.15, 0.82, 0.35]),
            (reach.risky_points, [1.00, 0.72, 0.05]),
            (reach.blocked_points, [0.85, 0.16, 0.16]),
        ):
            sub = _subsample_points(pts, vis_cfg.max_cloud_points_per_zone)
            if len(sub) > 0:
                cloud = o3d.geometry.PointCloud()
                cloud.points = o3d.utility.Vector3dVector(sub)
                cloud.paint_uniform_color(col)
                geometries.append(cloud)

    # 6. Реальный скан стойки (тёмно-серый)
    if stand_pcd is not None and not stand_pcd.is_empty():
        stand_vis = o3d.geometry.PointCloud(stand_pcd)
        stand_vis.paint_uniform_color([0.12, 0.12, 0.14])
        geometries.append(stand_vis)

    # 7. Фиолетовый скелет калибровочной позы (--calibrate)
    if vis_cfg.show_calibration_pose and calibration_joints is not None:
        geometries.extend(
            create_arm_geometry(calibration_joints, color=[0.65, 0.15, 0.90], link_radius=0.015)
        )

    o3d.visualization.draw_geometries(
        geometries,
        window_name="3-Link Articulated Manipulator: Uncertainty-Aware Reachability",
        width=1280,
        height=720,
    )


def save_report_plots(
    reach: ReachabilityResult,
    accuracy: AccuracyReport,
    output_dir: Path,
) -> None:
    """Сохраняет 2D-проекции (XY, XZ) со скелетами захвата и график снижения RMSE."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))

    for ax, (i, j, title, xlabel, ylabel) in zip(
        axes[:2],
        [
            (0, 1, "Top View (XY): Workspace & Grasp Poses", "X, m", "Y, m"),
            (0, 2, "Side View (XZ): 3-Link Arm & Targets", "X, m", "Z, m"),
        ],
    ):
        for pts, col, alpha, lbl, sz in (
            (reach.blocked_points, "#ef4444", 0.16, "Blocked", 2),
            (reach.safe_points, "#10b981", 0.24, "Safe", 2),
            (reach.risky_points, "#f59e0b", 0.55, "Risky (3*RMSE)", 3.5),
        ):
            sub = _subsample_points(pts, 6000)
            if len(sub) > 0:
                ax.scatter(sub[:, i], sub[:, j], s=sz, c=col, alpha=alpha, label=lbl)

        # Проекции найденных 3-звенных поз захвата и маркеров целей
        for assess in reach.target_assessments:
            col = STATUS_COLORS_HEX[assess.status]
            if assess.best_joints is not None:
                jpts = np.vstack(assess.best_joints)
                ax.plot(jpts[:, i], jpts[:, j], "-o", color=col, linewidth=2.2, markersize=4.5, zorder=4)

            c = assess.target.center
            ax.scatter(
                c[i], c[j], s=140, marker="*", edgecolors="black", linewidths=0.8, c=col, zorder=6
            )
            ax.annotate(
                f"T{assess.target.obj_id} ({assess.status})",
                (c[i], c[j]),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=8,
                fontweight="bold",
            )

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.axis("equal")
        ax.grid(True, alpha=0.3)

    axes[0].legend(markerscale=3, loc="upper left", fontsize=8)

    # График 3: Снижение шума RMSE плоскости пола
    ax = axes[2]
    stages = ["Raw Cloud", "Filtered\n(Voxel+SOR+MLS)"]
    vals = [accuracy.floor_rmse_raw_mm, accuracy.floor_rmse_filtered_mm]
    bars = ax.bar(stages, vals, color=["#e76f51", "#2a9d8f"], width=0.48)
    ax.set_title(f"Floor Plane Noise (RANSAC+SVD RMSE)\nNoise Reduction: {accuracy.rmse_improvement_pct:.1f}%")
    ax.set_ylabel("RMSE, mm")
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(0.1, val * 0.03),
            f"{val:.2f} mm",
            ha="center",
            fontweight="bold",
        )

    plt.tight_layout()
    plot_path = output_dir / "workspace_report.png"
    plt.savefig(plot_path, dpi=220)
    plt.close(fig)
    print(f"[OK] Графики для отчёта и слайдов сохранены: {plot_path}")
