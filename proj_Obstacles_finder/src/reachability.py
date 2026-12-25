from dataclasses import dataclass
import numpy as np

from config import ManipulatorConfig
from src.kinematics import ArticulatedManipulator
from src.objects import DetectedObject
from src.occupancy import OccupancyGrid


JointTuple = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


@dataclass
class TargetAssessment:
    target: DetectedObject
    status: str                                    # "SAFE", "RISKY", "UNREACHABLE"
    min_dist_safe_m: float
    min_dist_risky_m: float
    best_joints: JointTuple | None                 # 3D-координаты (p0, p1, p2, p3) лучшей позы захвата
    best_config_deg: tuple[float, float, float, float] | None  # Углы (t1, t2, t3, t4) в градусах


@dataclass
class ReachabilityResult:
    safe_points: np.ndarray                        # Зелёная зона (гарантированно достижимо)
    risky_points: np.ndarray                       # Жёлтая зона (риск из-за погрешности датчика)
    blocked_points: np.ndarray                     # Красная зона (коллизия)
    safe_ratio: float
    risky_ratio: float
    blocked_ratio: float
    safe_volume_m3: float
    total_volume_m3: float
    target_assessments: list[TargetAssessment]


def _estimate_volume(points: np.ndarray, voxel_size: float = 0.05) -> float:
    if len(points) == 0:
        return 0.0
    voxels = np.unique(np.floor(points / voxel_size).astype(np.int32), axis=0)
    return float(len(voxels) * (voxel_size ** 3))


def _check_all_links_collision(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    occ: OccupancyGrid,
    cfg: ManipulatorConfig,
) -> np.ndarray:
    """
    Проверяет на столкновение ВСЕ 3 подвижных звена манипулятора:
      - нижнее плечо p0 -> p1 (отступ 15% от основания),
      - среднее плечо p1 -> p2,
      - кисть p2 -> p3.
    """
    n = len(p0)
    collides = np.zeros(n, dtype=bool)
    wrist_steps = max(5, cfg.link_check_steps // 2)

    for start, end, t_min, steps in (
        (p0, p1, 0.15, cfg.link_check_steps),
        (p1, p2, 0.10, cfg.link_check_steps),
        (p2, p3, 0.20, wrist_steps),
    ):
        for t in np.linspace(t_min, 1.0, steps):
            pts = (1.0 - t) * start + t * end
            collides |= occ.check_points_occupied(pts)

    return collides


def _assess_single_target(
    target: DetectedObject,
    manipulator: ArticulatedManipulator,
    nominal_occ: OccupancyGrid,
    inflated_occ: OccupancyGrid,
    global_configs: np.ndarray,
    global_joints: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    global_safe_mask: np.ndarray,
    global_risky_mask: np.ndarray,
    cfg: ManipulatorConfig,
    seed_offset: int,
) -> TargetAssessment:
    """
    Оценивает достижимость одной цели: объединяет глобальные сэмплы с прицельным
    добором по азимуту цели и сохраняет самую точную 3D-позу захвата.
    """
    # Прицельный добор конфигураций по азимуту цели
    f_configs = manipulator.sample_focused_configurations(
        target.center, n_samples=cfg.target_refinement_samples, seed=100 + seed_offset
    )
    fp0, fp1, fp2, fp3 = manipulator.forward_kinematics_batch(f_configs)
    f_nom = _check_all_links_collision(fp0, fp1, fp2, fp3, nominal_occ, cfg)
    f_inf = _check_all_links_collision(fp0, fp1, fp2, fp3, inflated_occ, cfg)
    f_safe = (~f_nom) & (~f_inf)
    f_risky = (~f_nom) & f_inf

    gp0, gp1, gp2, gp3 = global_joints

    # Объединяем кандидатов (глобальные + прицельные) отдельно для SAFE и RISKY
    safe_p3 = np.vstack([gp3[global_safe_mask], fp3[f_safe]])
    risky_p3 = np.vstack([gp3[global_risky_mask], fp3[f_risky]])

    d_safe = float(np.linalg.norm(safe_p3 - target.center, axis=1).min()) if len(safe_p3) > 0 else float("inf")
    d_risky = float(np.linalg.norm(risky_p3 - target.center, axis=1).min()) if len(risky_p3) > 0 else float("inf")

    best_joints: JointTuple | None = None
    best_config_deg: tuple[float, float, float, float] | None = None

    if d_safe <= cfg.target_grasp_tolerance_m:
        status = "SAFE"
        all_cfgs = np.vstack([global_configs[global_safe_mask], f_configs[f_safe]])
        all_p0 = np.vstack([gp0[global_safe_mask], fp0[f_safe]])
        all_p1 = np.vstack([gp1[global_safe_mask], fp1[f_safe]])
        all_p2 = np.vstack([gp2[global_safe_mask], fp2[f_safe]])
        best_i = int(np.argmin(np.linalg.norm(safe_p3 - target.center, axis=1)))
        best_joints = (all_p0[best_i], all_p1[best_i], all_p2[best_i], safe_p3[best_i])
        best_config_deg = tuple(float(np.rad2deg(v)) for v in all_cfgs[best_i])
    elif d_risky <= cfg.target_grasp_tolerance_m:
        status = "RISKY"
        all_cfgs = np.vstack([global_configs[global_risky_mask], f_configs[f_risky]])
        all_p0 = np.vstack([gp0[global_risky_mask], fp0[f_risky]])
        all_p1 = np.vstack([gp1[global_risky_mask], fp1[f_risky]])
        all_p2 = np.vstack([gp2[global_risky_mask], fp2[f_risky]])
        best_i = int(np.argmin(np.linalg.norm(risky_p3 - target.center, axis=1)))
        best_joints = (all_p0[best_i], all_p1[best_i], all_p2[best_i], risky_p3[best_i])
        best_config_deg = tuple(float(np.rad2deg(v)) for v in all_cfgs[best_i])
    else:
        status = "UNREACHABLE"

    return TargetAssessment(
        target=target,
        status=status,
        min_dist_safe_m=d_safe,
        min_dist_risky_m=d_risky,
        best_joints=best_joints,
        best_config_deg=best_config_deg,
    )


def evaluate_reachability(
    manipulator: ArticulatedManipulator,
    nominal_occ: OccupancyGrid,
    inflated_occ: OccupancyGrid,
    targets: list[DetectedObject],
    cfg: ManipulatorConfig,
) -> ReachabilityResult:
    """
    Двойной прогон Монте-Карло для 3-звенного манипулятора (номинальная vs
    раздутая на погрешность сенсора карта) + прицельная оценка каждой цели.
    """
    configs = manipulator.sample_configurations(cfg.n_samples)
    p0, p1, p2, p3 = manipulator.forward_kinematics_batch(configs)

    collides_nom = _check_all_links_collision(p0, p1, p2, p3, nominal_occ, cfg)
    collides_inf = _check_all_links_collision(p0, p1, p2, p3, inflated_occ, cfg)

    safe_mask = (~collides_nom) & (~collides_inf)
    risky_mask = (~collides_nom) & collides_inf
    blocked_mask = collides_nom

    safe_pts = p3[safe_mask]
    risky_pts = p3[risky_mask]
    blocked_pts = p3[blocked_mask]

    assessments: list[TargetAssessment] = [
        _assess_single_target(
            target=tgt,
            manipulator=manipulator,
            nominal_occ=nominal_occ,
            inflated_occ=inflated_occ,
            global_configs=configs,
            global_joints=(p0, p1, p2, p3),
            global_safe_mask=safe_mask,
            global_risky_mask=risky_mask,
            cfg=cfg,
            seed_offset=idx,
        )
        for idx, tgt in enumerate(targets)
    ]

    n = len(configs)
    return ReachabilityResult(
        safe_points=safe_pts,
        risky_points=risky_pts,
        blocked_points=blocked_pts,
        safe_ratio=float(len(safe_pts) / n),
        risky_ratio=float(len(risky_pts) / n),
        blocked_ratio=float(len(blocked_pts) / n),
        safe_volume_m3=_estimate_volume(safe_pts),
        total_volume_m3=_estimate_volume(p3),
        target_assessments=assessments,
    )
