import argparse
from dataclasses import replace
from pathlib import Path
import open3d as o3d

from config import (
    AutoCalibConfig,
    FilterConfig,
    ManipulatorConfig,
    ObjectDetectionConfig,
    OccupancyConfig,
    PathConfig,
    PlaneSegmentationConfig,
    SCENARIOS,
    VirtualSceneConfig,
    VisualizationConfig,
)
from src.autocalib import auto_calibrate_raw_colmap, measure_stand_angles_from_cloud
from src.filtering import run_filtering_pipeline
from src.io_utils import generate_demo_scene, load_point_cloud, save_point_cloud, save_summary_json
from src.kinematics import ArticulatedManipulator
from src.metrics import compute_adaptive_safety_margin, evaluate_reconstruction_accuracy
from src.objects import detect_and_classify_objects
from src.obstacles import inject_virtual_objects
from src.occupancy import OccupancyGrid
from src.planes import segment_scene_planes
from src.reachability import evaluate_reachability
from src.visualization import save_report_plots, show_3d_scene


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Реконструкция рабочей зоны 3-звенного манипулятора и оценка достижимости."
    )
    parser.add_argument(
        "--raw-colmap",
        type=Path,
        default=None,
        help="Сырое облако из COLMAP (например, data/raw/fused.ply): автовыравнивание, "
             "масштаб в метры по замерам из config.py, измерение углов и автовырезание стойки.",
    )
    parser.add_argument(
        "--up-axis",
        type=str,
        choices=["auto", "-y", "+y", "+z", "-z"],
        default=AutoCalibConfig.up_axis_hint,
        help="Подсказка направления «вверх» для --raw-colmap (по умолчанию: auto).",
    )
    parser.add_argument(
        "--measure-stand",
        type=Path,
        default=None,
        help="Только измерить длины и углы звеньев из отдельного облака стойки (.ply) и выйти.",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        choices=list(SCENARIOS.keys()),
        default=VirtualSceneConfig.scenario,
        help=f"Сценарий виртуальных объектов (по умолчанию: {VirtualSceneConfig.scenario}).",
    )
    parser.add_argument(
        "--no-virtual",
        action="store_true",
        help="Отключить виртуальные объекты (использовать только реальный .ply).",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Не открывать 3D-окно Open3D (только расчёт, JSON и графики).",
    )
    parser.add_argument(
        "--show-cloud",
        action="store_true",
        help="Показать в 3D-окне прореженное облако всей рабочей зоны (светофор).",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Отобразить фиолетовый 3D-скелет калибровочной позы поверх stand_only.ply.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Переопределить число глобальных сэмплов Монте-Карло.",
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=None,
        help="Путь к .ply/.pcd файлу уже выровненной сцены (переопределяет PathConfig.obstacles_ply).",
    )
    parser.add_argument(
        "--stand",
        type=Path,
        default=None,
        help="Путь к .ply/.pcd файлу стойки (переопределяет PathConfig.stand_ply).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    paths = PathConfig()
    calib_cfg = AutoCalibConfig(up_axis_hint=args.up_axis)
    vscene_cfg = VirtualSceneConfig(enabled=not args.no_virtual, scenario=args.scenario)
    filter_cfg = FilterConfig()
    plane_cfg = PlaneSegmentationConfig()
    obj_cfg = ObjectDetectionConfig()
    occ_cfg = OccupancyConfig()
    robot_cfg = ManipulatorConfig()
    if args.samples is not None:
        robot_cfg = replace(robot_cfg, n_samples=args.samples)
    vis_cfg = VisualizationConfig(
        show_workspace_cloud=args.show_cloud,
        show_calibration_pose=args.calibrate,
    )

    # Быстрый режим измерения углов из отдельного файла стойки
    if args.measure_stand is not None:
        print(f"[MEASURE] Анализ углов стойки из: {args.measure_stand}")
        st_pcd = load_point_cloud(args.measure_stand)
        m = measure_stand_angles_from_cloud(st_pcd, robot_cfg)
        pose = m["pose_deg"]
        print(f"          Угол 1-го звена к полу:       {m['pole_floor_angle_deg']:.1f}°")
        print(f"          Внутренний угол 1-2 звено:    {m['interior_angle_12_deg']:.1f}°")
        if m["interior_angle_23_deg"] is not None:
            print(f"          Внутренний угол 2-3 звено:    {m['interior_angle_23_deg']:.1f}°")
        print(
            f"          Готовая calibration_pose_deg: "
            f"({pose[0]:.1f}, {pose[1]:.1f}, {pose[2]:.1f}, {pose[3]:.1f})"
        )
        return

    obstacles_path = args.scene if args.scene is not None else paths.obstacles_ply
    stand_path = args.stand if args.stand is not None else paths.stand_ply

    # Автоопределение сырого COLMAP-файла: если передан --raw-colmap ИЛИ в data/raw/ лежит fused.ply без scene_obstacles.ply
    raw_colmap_path = args.raw_colmap
    if raw_colmap_path is None and args.scene is None and (not obstacles_path.exists()) and paths.raw_colmap_ply.exists():
        raw_colmap_path = paths.raw_colmap_ply

    autocalib_info = None

    # 1. Загрузка реальных данных (сырой COLMAP с автокалибровкой / готовые .ply / демо-сцена)
    if raw_colmap_path is not None:
        print(f"[1/6] Автокалибровка сырого облака COLMAP (без CloudCompare): {raw_colmap_path}")
        raw_full = load_point_cloud(raw_colmap_path)
        calib_res = auto_calibrate_raw_colmap(raw_full, robot_cfg, calib_cfg)
        raw_scene = calib_res.scene_pcd
        stand_pcd = calib_res.stand_pcd

        # Подставляем реально измеренные из облака углы в калибровочную позу
        robot_cfg = replace(robot_cfg, calibration_pose_deg=calib_res.estimated_pose_deg)
        p = calib_res.estimated_pose_deg
        print(
            f"      Масштаб={calib_res.scale_factor:.4f} м/ед | Вырезано точек стойки: {calib_res.stand_points_removed}"
        )
        print(
            f"      Длины: L1={calib_res.measured_link1_m * 100:.1f} см (якорь 92 см), "
            f"L2={calib_res.measured_link2_m * 100:.1f} см (реал. 77 см, ошибка {calib_res.boom_length_error_mm:.1f} мм / "
            f"{calib_res.boom_length_error_pct:.1f}%)"
            + (f", L3={calib_res.measured_link3_m * 100:.1f} см" if calib_res.measured_link3_m else "")
        )
        print(
            f"      Углы из облака: пол-L1={calib_res.pole_floor_angle_deg:.1f}°, "
            f"внутр. L1-L2={calib_res.interior_angle_12_deg:.1f}°"
            + (
                f", внутр. L2-L3={calib_res.interior_angle_23_deg:.1f}°"
                if calib_res.interior_angle_23_deg is not None
                else " (L3: угол из config.py)"
            )
        )
        print(f"      calibration_pose_deg = ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}, {p[3]:.1f})")

        if calib_cfg.save_calibrated_clouds:
            save_point_cloud(raw_scene, paths.output_dir / "scene_calibrated.ply")
            save_point_cloud(stand_pcd, paths.output_dir / "stand_calibrated.ply")

        autocalib_info = {
            "scale_factor": round(calib_res.scale_factor, 5),
            "stand_points_removed": calib_res.stand_points_removed,
            "measured_link1_cm": round(calib_res.measured_link1_m * 100.0, 2),
            "measured_link2_cm": round(calib_res.measured_link2_m * 100.0, 2),
            "measured_link3_cm": round(calib_res.measured_link3_m * 100.0, 2) if calib_res.measured_link3_m else None,
            "boom_length_error_mm": round(calib_res.boom_length_error_mm, 2),
            "boom_length_error_pct": round(calib_res.boom_length_error_pct, 2),
            "pole_floor_angle_deg": round(calib_res.pole_floor_angle_deg, 2),
            "interior_angle_12_deg": round(calib_res.interior_angle_12_deg, 2),
            "interior_angle_23_deg": round(calib_res.interior_angle_23_deg, 2) if calib_res.interior_angle_23_deg is not None else None,
            "estimated_pose_deg": [round(x, 2) for x in calib_res.estimated_pose_deg],
        }
    elif obstacles_path.exists():
        print(f"[1/6] Загрузка реального облака: {obstacles_path}")
        raw_scene = load_point_cloud(obstacles_path)
        stand_pcd = load_point_cloud(stand_path) if stand_path.exists() else None
    else:
        print("[1/6] Файлы в data/raw/ не найдены — запуск на демо-сцене с фоном...")
        raw_scene, stand_pcd = generate_demo_scene()

    if vscene_cfg.enabled and vscene_cfg.get_objects():
        print(f"      Сценарий '{vscene_cfg.scenario}': инъекция виртуальных объектов ДО фильтрации.")
        raw_scene = inject_virtual_objects(raw_scene, vscene_cfg)

    # 2. Фильтрация сигнала (Spherical ROI -> Voxel -> SOR -> MLS)
    print("[2/6] Обрезка фона (Spherical ROI) и фильтрация сигнала (Voxel -> SOR -> MLS)...")
    flt = run_filtering_pipeline(
        raw_scene,
        filter_cfg,
        workspace_center=robot_cfg.workspace_center,
        workspace_radius_m=robot_cfg.workspace_bounding_radius_m,
    )
    save_point_cloud(flt.mls_pcd, paths.output_dir / "scene_filtered.ply")
    print(
        f"      Точек: сырое={flt.raw_count} -> ROI={flt.spherical_count} (-{flt.distant_removed} фона) -> "
        f"voxel={flt.voxel_count} -> SOR/MLS={flt.sor_count} (-{flt.outliers_removed} выбросов)"
    )

    # 3. Последовательный RANSAC + SVD (пол и столешницы) + DBSCAN объектов
    print("[3/6] Сегментация плоскостей (Sequential RANSAC + SVD) и объектов (DBSCAN + OBB)...")
    plane_res = segment_scene_planes(flt.mls_pcd, plane_cfg)
    obj_res = detect_and_classify_objects(plane_res.non_support_pcd, obj_cfg)
    print(
        f"      Плоскостей всего: {len(plane_res.planes)} | "
        f"Пол: RMSE={plane_res.floor_rmse_m * 1000:.2f} мм | "
        f"Приподнятых опорных плоскостей (столешниц): {len(plane_res.elevated_planes)}"
    )
    print(
        f"      Обнаружено DBSCAN: препятствий={len(obj_res.obstacles)}, целей захвата={len(obj_res.targets)}"
    )

    # 4. Двойная 3D Occupancy Grid (препятствия + столешницы, БЕЗ пола и БЕЗ целей)
    print("[4/6] Построение 3D Occupancy Grid с адаптивным запасом безопасности...")
    occ_source_pcd = o3d.geometry.PointCloud(obj_res.obstacles_pcd)
    if not plane_res.elevated_planes_pcd.is_empty():
        occ_source_pcd += plane_res.elevated_planes_pcd

    if occ_cfg.use_adaptive_safety_margin:
        margin_voxels, unc_rad_m = compute_adaptive_safety_margin(
            floor_rmse_m=plane_res.floor_rmse_m,
            voxel_size_m=occ_cfg.voxel_size,
            sigma_multiplier=occ_cfg.noise_sigma_multiplier,
            fallback_voxels=occ_cfg.safety_margin_voxels,
        )
    else:
        margin_voxels = occ_cfg.safety_margin_voxels
        unc_rad_m = margin_voxels * occ_cfg.voxel_size

    nominal_occ = OccupancyGrid(
        occ_source_pcd,
        occ_cfg,
        floor_plane=plane_res.floor_plane,
        floor_clearance_m=plane_cfg.floor_clearance_m,
        safety_margin_voxels=0,
    )
    inflated_occ = nominal_occ.with_safety_margin(margin_voxels)
    print(
        f"      Запас (3*RMSE) = {unc_rad_m * 1000:.1f} мм (+{margin_voxels} вокс.) | "
        f"Вокселей: ном.={nominal_occ.occupied_voxel_count}, с запасом={inflated_occ.occupied_voxel_count}"
    )

    # 5. Оценка достижимости 3-звенного манипулятора (светофор + точные позы захвата)
    print("[5/6] Расчёт кинематики 3-звенного манипулятора и достижимости (Монте-Карло)...")
    manipulator = ArticulatedManipulator(robot_cfg)
    reach = evaluate_reachability(
        manipulator=manipulator,
        nominal_occ=nominal_occ,
        inflated_occ=inflated_occ,
        targets=obj_res.targets,
        cfg=robot_cfg,
    )
    print(
        f"      Рабочая зона: SAFE={reach.safe_ratio * 100:.1f}% | "
        f"RISKY={reach.risky_ratio * 100:.1f}% | "
        f"BLOCKED={reach.blocked_ratio * 100:.1f}% "
        f"(безопасный объём: {reach.safe_volume_m3:.3f} из {reach.total_volume_m3:.3f} м^3)"
    )
    for a in reach.target_assessments:
        dims_cm = a.target.extent * 100.0
        pose_info = ""
        if a.best_config_deg is not None:
            t1, t2, t3, t4 = a.best_config_deg
            pose_info = f" | поза (град): yaw={t1:.1f}, L1={t2:.1f}, L2={t3:.1f}, L3={t4:.1f}"
        print(
            f"      -> Цель #{a.target.obj_id} ({dims_cm[0]:.0f}x{dims_cm[1]:.0f}x{dims_cm[2]:.0f} см): "
            f"[{a.status}] (точность подвода: {min(a.min_dist_safe_m, a.min_dist_risky_m) * 100:.1f} см){pose_info}"
        )

    # 6. Оценка точности, сохранение отчёта и 3D-визуализация
    print("[6/6] Оценка точности реконструкции и сохранение результатов...")
    accuracy = evaluate_reconstruction_accuracy(
        raw_spherical_pcd=flt.spherical_pcd,
        filtered_floor_rmse_m=plane_res.floor_rmse_m,
        stand_pcd=stand_pcd,
        measured_stand_height_m=robot_cfg.measured_stand_height_m,
        plane_cfg=plane_cfg,
    )
    print(
        f"      RMSE пола: до={accuracy.floor_rmse_raw_mm:.2f} мм -> "
        f"после={accuracy.floor_rmse_filtered_mm:.2f} мм "
        f"(снижение шума: {accuracy.rmse_improvement_pct:.1f}%)"
    )
    if accuracy.stand_scanned_height_m is not None:
        print(
            f"      Высота стойки в облаке: {accuracy.stand_scanned_height_m:.3f} м "
            f"(ошибка к оценке: {accuracy.stand_height_error_mm:.1f} мм / {accuracy.stand_height_error_pct:.2f}%)"
        )

    summary = {
        "scenario": vscene_cfg.scenario if vscene_cfg.enabled else "real_only",
        "autocalib": autocalib_info,
        "points": {
            "raw": flt.raw_count,
            "after_roi": flt.spherical_count,
            "after_voxel": flt.voxel_count,
            "after_sor_mls": flt.sor_count,
            "outliers_removed": flt.outliers_removed,
        },
        "planes": {
            "total_detected": len(plane_res.planes),
            "elevated_support_planes": len(plane_res.elevated_planes),
            "floor_rmse_raw_mm": round(accuracy.floor_rmse_raw_mm, 3),
            "floor_rmse_filtered_mm": round(accuracy.floor_rmse_filtered_mm, 3),
            "rmse_improvement_pct": round(accuracy.rmse_improvement_pct, 2),
        },
        "occupancy": {
            "voxel_size_m": occ_cfg.voxel_size,
            "adaptive_margin_voxels": margin_voxels,
            "uncertainty_radius_mm": round(unc_rad_m * 1000.0, 2),
            "nominal_voxels": nominal_occ.occupied_voxel_count,
            "inflated_voxels": inflated_occ.occupied_voxel_count,
        },
        "reachability": {
            "safe_pct": round(reach.safe_ratio * 100.0, 2),
            "risky_pct": round(reach.risky_ratio * 100.0, 2),
            "blocked_pct": round(reach.blocked_ratio * 100.0, 2),
            "safe_volume_m3": round(reach.safe_volume_m3, 4),
            "total_volume_m3": round(reach.total_volume_m3, 4),
        },
        "targets": [
            {
                "id": a.target.obj_id,
                "status": a.status,
                "center_m": [round(float(x), 3) for x in a.target.center],
                "extent_cm": [round(float(x * 100.0), 1) for x in a.target.extent],
                "best_config_deg": [round(x, 1) for x in a.best_config_deg] if a.best_config_deg else None,
            }
            for a in reach.target_assessments
        ],
    }
    save_summary_json(summary, paths.output_dir / "summary.json")
    save_report_plots(reach, accuracy, paths.output_dir)

    if not args.no_gui:
        cal_joints = manipulator.calibration_pose_joints() if vis_cfg.show_calibration_pose else None
        show_3d_scene(
            plane_res=plane_res,
            obj_res=obj_res,
            nominal_occ=nominal_occ,
            reach=reach,
            vis_cfg=vis_cfg,
            stand_pcd=stand_pcd,
            calibration_joints=cal_joints,
        )


if __name__ == "__main__":
    main()
