from dataclasses import dataclass
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from config import AutoCalibConfig, ManipulatorConfig
from src.planes import fit_plane_svd


@dataclass
class DetectedRod:
    """Найденный в 3D-облаке стержень (ось прямой + конечные точки)."""
    origin: np.ndarray        # Точка на оси (3,)
    direction: np.ndarray     # Единичный вектор направления (3,)
    p_start: np.ndarray       # Начало сегмента (3,)
    p_end: np.ndarray         # Конец сегмента (3,)
    length: float             # Длина сегмента в текущих единицах облака
    inlier_indices: np.ndarray


@dataclass
class AutoCalibResult:
    """Результат автоматического выравнивания, масштабирования и вырезания стойки."""
    scene_pcd: o3d.geometry.PointCloud         # Сцена в метрах без стойки (пол + фон)
    stand_pcd: o3d.geometry.PointCloud         # Вырезанная стойка в метрах, база в (0, 0, 0)
    scale_factor: float                        # Коэффициент перевода: meters = raw * scale_factor
    measured_link1_m: float                    # Длина 1-го звена после масштабирования (м)
    measured_link2_m: float                    # Измеренная длина 2-го звена (независимая проверка, м)
    measured_link3_m: float | None             # Измеренная длина 3-го звена (если выделено, м)
    pole_floor_angle_deg: float                # Угол 1-го звена к полу (около 90°)
    interior_angle_12_deg: float               # Внутренний угол между 1-й палкой и 2-м рычагом (град)
    interior_angle_23_deg: float | None        # Внутренний угол между 2-м рычагом и держателем (град)
    estimated_pose_deg: tuple[float, float, float, float]  # (yaw, theta2, theta3, theta4) для kinematics.py
    stand_points_removed: int
    boom_length_error_mm: float
    boom_length_error_pct: float


def _rotation_matrix_from_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Матрица поворота Родригеса, совмещающая единичный вектор v_from с v_to."""
    a = v_from / np.linalg.norm(v_from)
    b = v_to / np.linalg.norm(v_to)
    cross = np.cross(a, b)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    sin_a = float(np.linalg.norm(cross))

    if sin_a < 1e-8:
        if dot > 0.0:
            return np.eye(3, dtype=np.float64)
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis)
        return -np.eye(3) + 2.0 * np.outer(axis, axis)

    k = np.array([
        [0.0, -cross[2], cross[1]],
        [cross[2], 0.0, -cross[0]],
        [-cross[1], cross[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3) + k + (k @ k) * ((1.0 - dot) / (sin_a ** 2))


def _scene_characteristic_span(pts: np.ndarray) -> float:
    """Робастный масштаб облака (95-й - 5-й перцентиль), устойчивый к дальним выбросам."""
    q05 = np.percentile(pts, 5, axis=0)
    q95 = np.percentile(pts, 95, axis=0)
    return float(np.linalg.norm(q95 - q05))


def _fit_line_svd(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Уточняет 3D-прямую по точкам методом SVD: возвращает (centroid, unit_dir)."""
    centroid = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - centroid, full_matrices=False)
    direction = vh[0]
    direction /= np.linalg.norm(direction)
    return centroid, direction


def _ransac_3d_line(
    pts: np.ndarray,
    dist_threshold: float,
    num_iterations: int = 800,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Находит доминирующую 3D-прямую в массиве точек методом RANSAC + SVD-уточнение.
    Возвращает (origin, unit_direction, inlier_indices).
    """
    n = len(pts)
    if n < 6:
        return np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([], dtype=int)

    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, n, size=num_iterations)
    idx_b = rng.integers(0, n, size=num_iterations)

    best_inliers = np.array([], dtype=int)
    thresh_sq = dist_threshold ** 2

    for ia, ib in zip(idx_a, idx_b):
        if ia == ib:
            continue
        p0 = pts[ia]
        d = pts[ib] - p0
        dn = float(np.linalg.norm(d))
        if dn < dist_threshold * 1.5:
            continue
        u = d / dn
        rel = pts - p0
        proj = rel @ u
        perp = rel - np.outer(proj, u)
        dist_sq = np.einsum("ij,ij->i", perp, perp)
        inliers = np.where(dist_sq <= thresh_sq)[0]
        if len(inliers) > len(best_inliers):
            best_inliers = inliers

    if len(best_inliers) < 6:
        return np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([], dtype=int)

    origin, direction = _fit_line_svd(pts[best_inliers])
    rel = pts - origin
    proj = rel @ direction
    perp = rel - np.outer(proj, direction)
    dist_sq = np.einsum("ij,ij->i", perp, perp)
    refined_inliers = np.where(dist_sq <= thresh_sq)[0]
    if len(refined_inliers) >= 6:
        origin, direction = _fit_line_svd(pts[refined_inliers])
        best_inliers = refined_inliers

    return origin, direction, best_inliers


def _closest_points_between_lines(
    o1: np.ndarray, u1: np.ndarray,
    o2: np.ndarray, u2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Ближайшие точки (c1 на прямой 1, c2 на прямой 2) и расстояние между осями шарнира."""
    w0 = o1 - o2
    b = float(np.dot(u1, u2))
    denom = 1.0 - b * b
    if abs(denom) < 1e-8:
        c1 = o1
        c2 = o2 + np.dot(o1 - o2, u2) * u2
        return c1, c2, float(np.linalg.norm(c1 - c2))

    d = float(np.dot(u1, w0))
    e = float(np.dot(u2, w0))
    s = (b * e - d) / denom
    t = (e - b * d) / denom
    c1 = o1 + s * u1
    c2 = o2 + t * u2
    return c1, c2, float(np.linalg.norm(c1 - c2))


def _detect_floor_plane(
    work_pcd: o3d.geometry.PointCloud,
    scene_span: float,
    up_hint: str = "auto",
) -> tuple[np.ndarray, float]:
    """
    Находит плоскость пола в произвольно ориентированном сыром облаке COLMAP.
    Пол — крупнейшая доминирующая плоскость, по одну сторону от которой лежит
    большинство точек сцены. Возвращает (unit_normal_up, d).
    """
    pts = np.asarray(work_pcd.points)
    dist_thresh = max(1e-4, scene_span * 0.009)
    rem_idx = np.arange(len(pts))
    candidates: list[tuple[float, np.ndarray, float, int]] = []

    hint_vec = None
    if up_hint == "-y":
        hint_vec = np.array([0.0, -1.0, 0.0])
    elif up_hint == "+y":
        hint_vec = np.array([0.0, 1.0, 0.0])
    elif up_hint == "+z":
        hint_vec = np.array([0.0, 0.0, 1.0])
    elif up_hint == "-z":
        hint_vec = np.array([0.0, 0.0, -1.0])

    for _ in range(4):
        if len(rem_idx) < 200:
            break
        sub = work_pcd.select_by_index(rem_idx)
        _, loc_inl = sub.segment_plane(
            distance_threshold=dist_thresh,
            ransac_n=3,
            num_iterations=1200,
        )
        if len(loc_inl) < 200:
            break

        loc_inl = np.asarray(loc_inl, dtype=int)
        glob_inl = rem_idx[loc_inl]
        normal, d, _, _ = fit_plane_svd(pts[glob_inl])

        signed = pts @ normal + d
        pos_frac = float(np.mean(signed > -2.0 * dist_thresh))
        neg_frac = float(np.mean(signed < 2.0 * dist_thresh))
        if neg_frac > pos_frac:
            normal = -normal
            d = -d
            one_sided = neg_frac
        else:
            one_sided = pos_frac

        score = float(len(glob_inl)) * (one_sided ** 3)
        if hint_vec is not None:
            score *= max(0.05, float(abs(np.dot(normal, hint_vec))))
        candidates.append((score, normal, d, len(glob_inl)))

        mask = np.ones(len(rem_idx), dtype=bool)
        mask[loc_inl] = False
        rem_idx = rem_idx[mask]

    if not candidates:
        raise RuntimeError("Не удалось найти плоскость пола в сыром облаке.")

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_n, best_d, _ = candidates[0]
    return best_n, best_d


def _extract_rods_from_cluster(
    cluster_pts: np.ndarray,
    rod_radius: float,
) -> tuple[DetectedRod | None, DetectedRod | None, float]:
    """
    Ищет в кластере 2 сочленённых стержня (вертикальная штанга + наклонный рычаг)
    методом последовательного 3D Line RANSAC.
    """
    n = len(cluster_pts)
    if n < 30:
        return None, None, 0.0

    o1, u1, inl1 = _ransac_3d_line(cluster_pts, dist_threshold=rod_radius, num_iterations=900, seed=11)
    if len(inl1) < 12:
        return None, None, 0.0

    mask_rem = np.ones(n, dtype=bool)
    mask_rem[inl1] = False
    rem_idx = np.where(mask_rem)[0]
    if len(rem_idx) < 12:
        return None, None, 0.0

    rem_pts = cluster_pts[rem_idx]
    o2, u2, loc_inl2 = _ransac_3d_line(rem_pts, dist_threshold=rod_radius, num_iterations=900, seed=29)
    if len(loc_inl2) < 12:
        return None, None, 0.0
    inl2 = rem_idx[loc_inl2]

    def _build_rod(o: np.ndarray, u: np.ndarray, indices: np.ndarray) -> DetectedRod:
        if u[2] < 0:
            u = -u
        t_vals = (cluster_pts[indices] - o) @ u
        t_min = float(np.percentile(t_vals, 2))
        t_max = float(np.percentile(t_vals, 98))
        return DetectedRod(
            origin=o,
            direction=u,
            p_start=o + t_min * u,
            p_end=o + t_max * u,
            length=max(1e-6, t_max - t_min),
            inlier_indices=indices,
        )

    rod_a = _build_rod(o1, u1, inl1)
    rod_b = _build_rod(o2, u2, inl2)

    z_scale = max(1e-6, float(cluster_pts[:, 2].max()))
    score_a = abs(float(rod_a.direction[2])) - 0.5 * float(rod_a.p_start[2]) / z_scale
    score_b = abs(float(rod_b.direction[2])) - 0.5 * float(rod_b.p_start[2]) / z_scale
    pole_rod, boom_rod = (rod_a, rod_b) if score_a >= score_b else (rod_b, rod_a)

    inlier_ratio = float((len(inl1) + len(inl2)) / n)
    return pole_rod, boom_rod, inlier_ratio


def _refine_boom_and_detect_link3(
    stand_pts_m: np.ndarray,
    p1_m: np.ndarray,
    u2_init: np.ndarray,
    expected_link3_m: float,
    tube_radius_m: float = 0.026,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray | None, float | None]:
    """
    На плотном метрическом облаке стойки уточняет ось 2-го рычага (узкий радиус трубки ~2.6 см),
    отделяет кончик рычага p2_m от загнутого держателя микрофона и измеряет 3-е звено (u3, l3).
    """
    rel = stand_pts_m - p1_m
    proj = rel @ u2_init
    perp = np.linalg.norm(rel - np.outer(proj, u2_init), axis=1)
    # Инлайеры самой трубки 2-го рычага
    tube_mask = (perp <= tube_radius_m) & (proj >= -0.25)
    if np.sum(tube_mask) >= 20:
        o2_ref, u2_ref = _fit_line_svd(stand_pts_m[tube_mask])
        if np.dot(u2_ref, u2_init) < 0:
            u2_ref = -u2_ref
        rel = stand_pts_m - p1_m
        proj = rel @ u2_ref
        perp = np.linalg.norm(rel - np.outer(proj, u2_ref), axis=1)
        tube_mask = (perp <= tube_radius_m) & (proj >= 0.02)
    else:
        u2_ref = u2_init

    if np.sum(tube_mask) < 10:
        l2_m = float(np.percentile(proj[proj > 0], 98)) if np.any(proj > 0) else 0.0
        return u2_ref, l2_m, p1_m + l2_m * u2_ref, None, None

    # Конец трубки 2-го рычага (до изгиба держателя)
    l2_m = float(np.percentile(proj[tube_mask], 98))
    p2_m = p1_m + l2_m * u2_ref

    # Точки 3-го звена: рядом с кончиком p2_m, но НЕ лежащие внутри трубки 2-го рычага
    dists_tip = np.linalg.norm(stand_pts_m - p2_m[None, :], axis=1)
    search_r = max(0.08, expected_link3_m * 1.9)
    holder_mask = (dists_tip <= search_r) & (perp > tube_radius_m * 0.9) & (proj >= l2_m - 0.06)
    holder_pts = stand_pts_m[holder_mask]

    if len(holder_pts) < 8:
        return u2_ref, l2_m, p2_m, None, None

    # Уточняем шарнир p2_m и направление держателя u3 через 3D-прямую по точкам держателя
    o3, u3, inl3 = _ransac_3d_line(holder_pts, dist_threshold=0.022, num_iterations=400, seed=77)
    if len(inl3) >= 8:
        h_inliers = holder_pts[inl3]
        j2_on_boom, _, gap2 = _closest_points_between_lines(p1_m, u2_ref, o3, u3)
        # Если прямая держателя пересекает ось 2-го рычага рядом с кончиком — это точный шарнир p2!
        t_j2 = float(np.dot(j2_on_boom - p1_m, u2_ref))
        if gap2 <= 0.045 and abs(t_j2 - l2_m) <= 0.08:
            p2_m = p1_m + t_j2 * u2_ref
            l2_m = t_j2

        # Ориентируем u3 ОТ шарнира p2_m в сторону держателя
        if float(np.dot(h_inliers.mean(axis=0) - p2_m, u3)) < 0:
            u3 = -u3
        t3 = (h_inliers - p2_m) @ u3
        l3_m = float(np.percentile(t3[t3 > 0], 96)) if np.any(t3 > 0) else 0.0
        if expected_link3_m * 0.35 <= l3_m <= expected_link3_m * 2.2:
            return u2_ref, l2_m, p2_m, u3, l3_m

    # Фолбэк: направление от p2_m к дальней группе точек держателя
    rel_h = holder_pts - p2_m
    radii = np.linalg.norm(rel_h, axis=1)
    far_pts = holder_pts[radii >= np.percentile(radii, 65)]
    if len(far_pts) >= 4:
        vec3 = far_pts.mean(axis=0) - p2_m
        ln3 = float(np.linalg.norm(vec3))
        if expected_link3_m * 0.35 <= ln3 <= expected_link3_m * 2.2:
            return u2_ref, l2_m, p2_m, vec3 / ln3, float(np.percentile(radii, 95))

    return u2_ref, l2_m, p2_m, None, None


def _compute_kinematic_angles_deg(
    u1: np.ndarray,
    u2: np.ndarray,
    u3: np.ndarray | None,
    fallback_theta4_deg: float,
) -> tuple[float, float, float | None, tuple[float, float, float, float]]:
    """
    Вычисляет из 3D-направлений звеньев:
      - pole_floor_angle_deg: угол 1-го звена к полу (~90°);
      - interior_12_deg: внутренний угол между 1-м и 2-м звеном (напр. 130°);
      - interior_23_deg: внутренний угол между 2-м и 3-м звеном (или None);
      - pose_deg = (yaw, theta2, theta3, theta4) в системе координат ArticulatedManipulator.
    """
    u1 = u1 / np.linalg.norm(u1)
    u2 = u2 / np.linalg.norm(u2)
    if u1[2] < 0:
        u1 = -u1

    pole_floor_deg = float(90.0 - np.rad2deg(np.arccos(np.clip(u1[2], -1.0, 1.0))))
    interior_12_deg = float(np.rad2deg(np.arccos(np.clip(np.dot(-u1, u2), -1.0, 1.0))))

    yaw_rad = float(np.arctan2(u2[1], u2[0]))
    e_r = np.array([np.cos(yaw_rad), np.sin(yaw_rad), 0.0])
    e_z = np.array([0.0, 0.0, 1.0])

    a1_rad = float(np.arctan2(np.dot(u1, e_r), np.dot(u1, e_z)))
    a2_rad = float(np.arctan2(np.dot(u2, e_r), np.dot(u2, e_z)))

    theta2_deg = float(np.rad2deg(a1_rad))
    theta3_deg = float(np.rad2deg(a2_rad - a1_rad))

    interior_23_deg: float | None = None
    if u3 is not None:
        u3 = u3 / np.linalg.norm(u3)
        interior_23_deg = float(np.rad2deg(np.arccos(np.clip(np.dot(-u2, u3), -1.0, 1.0))))
        a3_rad = float(np.arctan2(np.dot(u3, e_r), np.dot(u3, e_z)))
        diff3 = (a3_rad - a2_rad + np.pi) % (2.0 * np.pi) - np.pi
        theta4_deg = float(np.rad2deg(diff3))
    else:
        theta4_deg = float(fallback_theta4_deg)

    pose_deg = (float(np.rad2deg(yaw_rad)), theta2_deg, theta3_deg, theta4_deg)
    return pole_floor_deg, interior_12_deg, interior_23_deg, pose_deg


def auto_calibrate_raw_colmap(
    raw_pcd: o3d.geometry.PointCloud,
    robot_cfg: ManipulatorConfig,
    calib_cfg: AutoCalibConfig,
) -> AutoCalibResult:
    """
    Полностью автоматическая подготовка сырого облака COLMAP без CloudCompare:
      1. Находит плоскость пола и выравнивает сцену по Z = 0.
      2. Ищет кластер манипулятора по геометрии сочленённых стержней (3D Line RANSAC).
      3. Вычисляет масштаб в метрах по реальной длине 1-го звена (92 см из config.py)
         и переносит основание стойки в (0, 0, 0).
      4. Уточняет 2-й рычаг и 3-е звено в метрах, измеряет точные 3D-углы звеньев
         и проверяет точность масштаба по длине 2-го рычага (77 см).
      5. Чисто вырезает стойку из исходного плотного облака.
    """
    raw_pts = np.asarray(raw_pcd.points, dtype=np.float64)
    if len(raw_pts) < 500:
        raise ValueError("Слишком мало точек в сыром облаке для автокалибровки.")

    raw_span = _scene_characteristic_span(raw_pts)
    work_voxel = max(1e-4, raw_span / 180.0)
    work_pcd = raw_pcd.voxel_down_sample(voxel_size=work_voxel)

    # 1. Автопоиск пола и поворот облака в Z = 0
    floor_n, floor_d = _detect_floor_plane(work_pcd, raw_span, up_hint=calib_cfg.up_axis_hint)
    rot_level = _rotation_matrix_from_vectors(floor_n, np.array([0.0, 0.0, 1.0]))

    work_pts_rot = np.asarray(work_pcd.points) @ rot_level.T
    floor_mask_tmp = np.abs(np.asarray(work_pcd.points) @ floor_n + floor_d) <= raw_span * 0.012
    z_floor_offset = (
        float(np.median(work_pts_rot[floor_mask_tmp, 2]))
        if floor_mask_tmp.any()
        else float(np.percentile(work_pts_rot[:, 2], 5))
    )
    work_pts_lvl = work_pts_rot - np.array([0.0, 0.0, z_floor_offset])

    work_lvl_pcd = o3d.geometry.PointCloud()
    work_lvl_pcd.points = o3d.utility.Vector3dVector(work_pts_lvl)

    # 2. Убираем пол и крупные вертикальные стены/шторы
    z_cut = raw_span * 0.015
    above_idx = np.where(work_pts_lvl[:, 2] > z_cut)[0]
    above_pcd = work_lvl_pcd.select_by_index(above_idx)
    above_pts = work_pts_lvl[above_idx]

    rem_above = np.arange(len(above_pts))
    for _ in range(2):
        if len(rem_above) < 400:
            break
        sub = above_pcd.select_by_index(rem_above)
        _, inl = sub.segment_plane(
            distance_threshold=raw_span * 0.012,
            ransac_n=3,
            num_iterations=800,
        )
        if len(inl) < max(350, int(0.18 * len(above_pts))):
            break
        inl = np.asarray(inl, dtype=int)
        n_wall, _, _, _ = fit_plane_svd(above_pts[rem_above[inl]])
        if abs(float(n_wall[2])) < 0.30:
            keep = np.ones(len(rem_above), dtype=bool)
            keep[inl] = False
            rem_above = rem_above[keep]
        else:
            break

    cand_pts = above_pts[rem_above]
    cand_pcd = o3d.geometry.PointCloud()
    cand_pcd.points = o3d.utility.Vector3dVector(cand_pts)

    # 3. DBSCAN + поиск кластера стойки по геометрии 2 сочленённых стержней
    db_eps = max(work_voxel * 2.8, raw_span * calib_cfg.cluster_eps_ratio)
    labels = np.asarray(cand_pcd.cluster_dbscan(eps=db_eps, min_points=20, print_progress=False))

    scene_z_max = float(np.percentile(cand_pts[:, 2], 98)) if len(cand_pts) else 1.0
    expected_ratio = robot_cfg.link2_length / max(1e-6, robot_cfg.base_height + robot_cfg.link1_length)
    rod_radius = max(work_voxel * 1.6, raw_span * 0.008)

    best_score = -1.0
    best_pack = None

    for lbl in sorted(set(labels)):
        if lbl == -1:
            continue
        c_idx = np.where(labels == lbl)[0]
        if len(c_idx) < 35:
            continue
        c_pts = cand_pts[c_idx]

        z_min = float(c_pts[:, 2].min())
        z_max = float(c_pts[:, 2].max())
        height = z_max - z_min
        if z_min > max(z_cut * 4.5, 0.14 * scene_z_max):
            continue
        if height < 0.12 * scene_z_max:
            continue

        xy_span = np.ptp(c_pts[:, :2], axis=0)
        if float(xy_span.max()) > 0.72 * raw_span:
            continue

        pole_rod, boom_rod, inlier_ratio = _extract_rods_from_cluster(c_pts, rod_radius=rod_radius)
        if pole_rod is None or boom_rod is None:
            continue

        cos_ang = abs(float(np.dot(pole_rod.direction, boom_rod.direction)))
        ang_deg = float(np.rad2deg(np.arccos(np.clip(cos_ang, 0.0, 1.0))))
        if ang_deg < 15.0 or ang_deg > 85.0:
            continue

        j1_on_pole, j1_on_boom, hinge_gap = _closest_points_between_lines(
            pole_rod.origin, pole_rod.direction,
            boom_rod.origin, boom_rod.direction,
        )
        if hinge_gap > 0.12 * height:
            continue

        if abs(float(pole_rod.direction[2])) < 0.45:
            continue
        t_floor = -float(pole_rod.origin[2] / pole_rod.direction[2])
        p0_raw = pole_rod.origin + t_floor * pole_rod.direction
        p1_raw = j1_on_pole
        l1_raw = float(np.linalg.norm(p1_raw - p0_raw))
        if l1_raw < 0.25 * height or l1_raw > 0.92 * height:
            continue

        boom_pts = c_pts[boom_rod.inlier_indices]
        t_boom = (boom_pts - j1_on_boom) @ boom_rod.direction
        pos_len = float(np.percentile(t_boom, 98)) if np.any(t_boom > 0) else 0.0
        neg_len = float(-np.percentile(t_boom, 2)) if np.any(t_boom < 0) else 0.0
        if pos_len >= neg_len:
            u2 = boom_rod.direction
            l2_raw = pos_len
        else:
            u2 = -boom_rod.direction
            l2_raw = neg_len
        p2_raw = p1_raw + l2_raw * u2

        if l2_raw < 0.20 * l1_raw:
            continue

        ratio_err = abs((l2_raw / l1_raw) - expected_ratio)
        ratio_score = float(np.exp(-2.0 * ratio_err))
        hinge_score = max(0.1, 1.0 - hinge_gap / (0.12 * height))
        score = (inlier_ratio ** 1.5) * ratio_score * hinge_score * (0.5 + 0.5 * abs(float(pole_rod.direction[2])))

        if score > best_score:
            best_score = score
            best_pack = (c_pts, p0_raw, p1_raw, p2_raw, pole_rod.direction, u2, l1_raw, l2_raw)

    if best_pack is None:
        raise RuntimeError(
            "Автокалибровка не нашла геометрию 2-звенной стойки в облаке. "
            "Попробуйте задать --up-axis -y (или +z) либо проверьте качество облака."
        )

    stand_work_pts, p0_raw, p1_raw, p2_raw, u1, u2_init, l1_raw, _ = best_pack

    # 4. Масштаб в метрах по реальному 1-му звену и перенос базы (0, 0, 0)
    real_l1_m = robot_cfg.base_height + robot_cfg.link1_length
    scale = real_l1_m / l1_raw

    all_pts_lvl = (raw_pts @ rot_level.T) - np.array([0.0, 0.0, z_floor_offset])
    all_pts_m = (all_pts_lvl - np.array([p0_raw[0], p0_raw[1], 0.0])) * scale

    stand_work_m = (stand_work_pts - np.array([p0_raw[0], p0_raw[1], 0.0])) * scale
    p1_m = (p1_raw - np.array([p0_raw[0], p0_raw[1], 0.0])) * scale
    p2_init_m = (p2_raw - np.array([p0_raw[0], p0_raw[1], 0.0])) * scale

    # 5. Вырезаем стойку из плотного облака
    tree = cKDTree(stand_work_m)
    dists, _ = tree.query(all_pts_m, k=1)
    is_stand = (dists <= calib_cfg.stand_extract_radius_m) & (all_pts_m[:, 2] > calib_cfg.stand_floor_margin_m)

    for a_pt, b_pt, r_tube in ((np.zeros(3), p1_m, 0.055), (p1_m, p2_init_m, 0.055)):
        ab = b_pt - a_pt
        ab_len = float(np.linalg.norm(ab))
        if ab_len > 1e-4:
            u_ab = ab / ab_len
            rel = all_pts_m - a_pt
            proj = rel @ u_ab
            perp = np.linalg.norm(rel - np.outer(proj, u_ab), axis=1)
            on_seg = (
                (proj >= -0.02)
                & (proj <= ab_len + 0.14)
                & (perp <= r_tube)
                & (all_pts_m[:, 2] > calib_cfg.stand_floor_margin_m)
            )
            is_stand |= on_seg

    stand_indices = np.where(is_stand)[0]
    scene_indices = np.where(~is_stand)[0]

    full_metric_pcd = o3d.geometry.PointCloud()
    full_metric_pcd.points = o3d.utility.Vector3dVector(all_pts_m)
    if raw_pcd.has_colors():
        full_metric_pcd.colors = raw_pcd.colors

    stand_pcd = full_metric_pcd.select_by_index(stand_indices)
    scene_pcd = full_metric_pcd.select_by_index(scene_indices)

    # 6. Уточняем 2-й рычаг и 3-е звено (держатель) на плотном метрическом облаке стойки
    stand_pts_m = np.asarray(stand_pcd.points)
    u2_ref, measured_l2_m, _, u3, measured_l3_m = _refine_boom_and_detect_link3(
        stand_pts_m=stand_pts_m,
        p1_m=p1_m,
        u2_init=u2_init,
        expected_link3_m=robot_cfg.link3_length,
    )

    pole_floor_deg, int_12_deg, int_23_deg, pose_deg = _compute_kinematic_angles_deg(
        u1=u1,
        u2=u2_ref,
        u3=u3,
        fallback_theta4_deg=robot_cfg.calibration_pose_deg[3],
    )

    boom_err_mm = abs(measured_l2_m - robot_cfg.link2_length) * 1000.0
    boom_err_pct = abs(measured_l2_m - robot_cfg.link2_length) / max(1e-6, robot_cfg.link2_length) * 100.0

    return AutoCalibResult(
        scene_pcd=scene_pcd,
        stand_pcd=stand_pcd,
        scale_factor=float(scale),
        measured_link1_m=float(l1_raw * scale),
        measured_link2_m=float(measured_l2_m),
        measured_link3_m=measured_l3_m,
        pole_floor_angle_deg=pole_floor_deg,
        interior_angle_12_deg=int_12_deg,
        interior_angle_23_deg=int_23_deg,
        estimated_pose_deg=pose_deg,
        stand_points_removed=int(len(stand_indices)),
        boom_length_error_mm=float(boom_err_mm),
        boom_length_error_pct=float(boom_err_pct),
    )


def measure_stand_angles_from_cloud(
    stand_pcd: o3d.geometry.PointCloud,
    robot_cfg: ManipulatorConfig,
) -> dict[str, float | tuple[float, float, float, float] | None]:
    """
    Измеряет углы и длины звеньев напрямую из уже вырезанного облака стойки (stand_only.ply).
    """
    pts = np.asarray(stand_pcd.points, dtype=np.float64)
    if len(pts) < 30:
        raise ValueError("Слишком мало точек в облаке стойки для измерения углов.")

    span = _scene_characteristic_span(pts)
    pole_rod, boom_rod, _ = _extract_rods_from_cluster(pts, rod_radius=max(0.024, span * 0.02))
    if pole_rod is None or boom_rod is None:
        raise RuntimeError("Не удалось выделить 2 стержня в облаке стойки.")

    j1_pole, j1_boom, _ = _closest_points_between_lines(
        pole_rod.origin, pole_rod.direction,
        boom_rod.origin, boom_rod.direction,
    )
    z_min = float(np.percentile(pts[:, 2], 1))
    t_base = (z_min - float(pole_rod.origin[2])) / float(pole_rod.direction[2])
    p0 = pole_rod.origin + t_base * pole_rod.direction
    p1 = j1_pole

    boom_pts = pts[boom_rod.inlier_indices]
    t_boom = (boom_pts - j1_boom) @ boom_rod.direction
    pos_len = float(np.percentile(t_boom, 98)) if np.any(t_boom > 0) else 0.0
    neg_len = float(-np.percentile(t_boom, 2)) if np.any(t_boom < 0) else 0.0
    u2_init = boom_rod.direction if pos_len >= neg_len else -boom_rod.direction

    u2_ref, l2_m, _, u3, l3_m = _refine_boom_and_detect_link3(
        stand_pts_m=pts,
        p1_m=p1,
        u2_init=u2_init,
        expected_link3_m=robot_cfg.link3_length,
    )
    pole_floor_deg, int_12_deg, int_23_deg, pose_deg = _compute_kinematic_angles_deg(
        u1=pole_rod.direction,
        u2=u2_ref,
        u3=u3,
        fallback_theta4_deg=robot_cfg.calibration_pose_deg[3],
    )
    return {
        "link1_m": float(np.linalg.norm(p1 - p0)),
        "link2_m": float(l2_m),
        "link3_m": l3_m,
        "pole_floor_angle_deg": pole_floor_deg,
        "interior_angle_12_deg": int_12_deg,
        "interior_angle_23_deg": int_23_deg,
        "pose_deg": pose_deg,
    }
