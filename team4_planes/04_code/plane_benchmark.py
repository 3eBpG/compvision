import argparse
import html
import os
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial import cKDTree


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CLOUDS_DIR = PROJECT_ROOT / "03_clouds_ply"
RESULTS_DIR = PROJECT_ROOT / "05_results"
DEMO_DIR = PROJECT_ROOT / "demo_data"


@dataclass
class PlaneSegment:
    """Единый формат найденной плоскости для обоих алгоритмов."""
    normal: np.ndarray      # единичная нормаль (3,)
    d: float                # свободный член ax + by + cz + d = 0
    indices: np.ndarray     # индексы точек плоскости в предобработанном облаке
    rms: float              # среднеквадратичное отклонение точек от плоскости (в метрах)
    centroid: np.ndarray    # центр масс точек плоскости (3,)


def fit_plane_svd(points: np.ndarray) -> Tuple[np.ndarray, float, float, np.ndarray]:
    """Точная аппроксимация плоскости методом PCA/SVD и расчёт RMS."""
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    norm_len = np.linalg.norm(normal)
    normal = normal / norm_len if norm_len > 0 else np.array([0.0, 0.0, 1.0])
    d = -float(np.dot(normal, centroid))
    dists = np.abs(points @ normal + d)
    rms = float(np.sqrt(np.mean(dists ** 2)))
    return normal, d, rms, centroid


def dihedral_angle_deg(n1: np.ndarray, n2: np.ndarray) -> float:
    """Острый/прямой двугранный угол между двумя плоскостями в градусах [0, 90]."""
    cos_val = np.clip(abs(float(np.dot(n1, n2))), 0.0, 1.0)
    return float(np.degrees(np.arccos(cos_val)))


class PlaneDetector(ABC):
    """Единый интерфейс алгоритмов выделения плоскостей."""

    def __init__(self, name: str, params: dict):
        self.name = name
        self.params = params

    @abstractmethod
    def detect(self, pcd: o3d.geometry.PointCloud) -> Tuple[List[PlaneSegment], float]:
        """Возвращает (список найденных плоскостей, время работы в секундах)."""
        pass


class SequentialRANSACDetector(PlaneDetector):
    """Алгоритм 1: Последовательный RANSAC."""

    def __init__(
        self,
        distance_threshold: float = 0.04,
        ransac_n: int = 3,
        num_iterations: int = 2000,
        min_points: int = 300,
        max_planes: int = 10,
    ):
        params = {
            "distance_threshold": distance_threshold,
            "ransac_n": ransac_n,
            "num_iterations": num_iterations,
            "min_points": min_points,
            "max_planes": max_planes,
        }
        super().__init__("Sequential RANSAC", params)

    def detect(self, pcd: o3d.geometry.PointCloud) -> Tuple[List[PlaneSegment], float]:
        t0 = time.perf_counter()
        all_points = np.asarray(pcd.points)
        remaining_idx = np.arange(len(all_points))
        segments: List[PlaneSegment] = []

        for _ in range(self.params["max_planes"]):
            if len(remaining_idx) < self.params["min_points"]:
                break

            sub_pcd = o3d.geometry.PointCloud()
            sub_pcd.points = o3d.utility.Vector3dVector(all_points[remaining_idx])

            _, local_inliers = sub_pcd.segment_plane(
                distance_threshold=self.params["distance_threshold"],
                ransac_n=self.params["ransac_n"],
                num_iterations=self.params["num_iterations"],
            )

            if len(local_inliers) < self.params["min_points"]:
                break

            local_inliers = np.asarray(local_inliers, dtype=int)
            global_inliers = remaining_idx[local_inliers]
            plane_pts = all_points[global_inliers]

            normal, d, rms, centroid = fit_plane_svd(plane_pts)
            segments.append(PlaneSegment(normal, d, global_inliers, rms, centroid))

            mask = np.ones(len(remaining_idx), dtype=bool)
            mask[local_inliers] = False
            remaining_idx = remaining_idx[mask]

        elapsed = time.perf_counter() - t0
        return segments, elapsed


class RegionGrowingDetector(PlaneDetector):
    """Алгоритм 2: Региональный рост с усреднением нормали региона."""

    def __init__(
        self,
        k_normal: int = 45,
        k_grow: int = 16,
        angle_threshold_deg: float = 15.0,
        curvature_threshold: float = 0.08,
        min_points: int = 300,
        max_planes: int = 10,
    ):
        params = {
            "k_normal": k_normal,
            "k_grow": k_grow,
            "angle_threshold_deg": angle_threshold_deg,
            "curvature_threshold": curvature_threshold,
            "min_points": min_points,
            "max_planes": max_planes,
        }
        super().__init__("Region Growing", params)

    def detect(self, pcd: o3d.geometry.PointCloud) -> Tuple[List[PlaneSegment], float]:
        t0 = time.perf_counter()
        points = np.asarray(pcd.points)
        n_pts = len(points)
        if n_pts < 3:
            return [], time.perf_counter() - t0

        k_n = min(self.params["k_normal"], n_pts)
        k_g = min(self.params["k_grow"], k_n)

        tree = cKDTree(points)
        _, neighbors_idx = tree.query(points, k=k_n)

        neigh_pts = points[neighbors_idx]
        centered = neigh_pts - neigh_pts.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", centered, centered) / k_n
        eigvals, eigvecs = np.linalg.eigh(cov)

        normals = eigvecs[:, :, 0]
        curvature = eigvals[:, 0] / (eigvals.sum(axis=1) + 1e-12)

        order = np.argsort(curvature)
        visited = np.zeros(n_pts, dtype=bool)
        cos_thresh = np.cos(np.radians(self.params["angle_threshold_deg"]))
        curv_thresh = self.params["curvature_threshold"]

        raw_regions: List[np.ndarray] = []

        for seed in order:
            if visited[seed]:
                continue
            if curvature[seed] > curv_thresh:
                break

            visited[seed] = True
            region = [seed]
            queue = deque([seed])
            normal_sum = normals[seed].copy()
            region_normal = normals[seed].copy()

            while queue:
                curr = queue.popleft()
                for nb in neighbors_idx[curr, 1:k_g]:
                    if visited[nb]:
                        continue
                    nb_n = normals[nb]
                    dot_reg = float(np.dot(region_normal, nb_n))
                    if abs(dot_reg) < cos_thresh:
                        continue

                    visited[nb] = True
                    region.append(nb)

                    if dot_reg < 0:
                        normal_sum -= nb_n
                    else:
                        normal_sum += nb_n

                    if len(region) % 25 == 0:
                        n_len = float(np.linalg.norm(normal_sum))
                        if n_len > 1e-9:
                            region_normal = normal_sum / n_len

                    if curvature[nb] <= curv_thresh:
                        queue.append(nb)

            if len(region) >= self.params["min_points"]:
                raw_regions.append(np.asarray(region, dtype=int))

        raw_regions.sort(key=len, reverse=True)
        segments: List[PlaneSegment] = []
        for idx_arr in raw_regions[: self.params["max_planes"]]:
            normal, d, rms, centroid = fit_plane_svd(points[idx_arr])
            segments.append(PlaneSegment(normal, d, idx_arr, rms, centroid))

        elapsed = time.perf_counter() - t0
        return segments, elapsed


def preprocess_cloud(
    pcd: o3d.geometry.PointCloud,
    scale: float = 1.0,
    voxel_size: float = 0.03,
) -> o3d.geometry.PointCloud:
    """Масштабирование, воксельное прореживание и статистическая чистка выбросов."""
    cloud = o3d.geometry.PointCloud(pcd)
    if scale != 1.0:
        cloud.scale(scale, center=(0.0, 0.0, 0.0))
    if voxel_size > 0:
        cloud = cloud.voxel_down_sample(voxel_size=voxel_size)
    cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    return cloud


def evaluate_predictions(
    segments: List[PlaneSegment],
    expected_planes: int,
    gt_angles_deg: List[float],
    total_points: int,
) -> Dict[str, float]:
    """Честный расчёт метрик с фильтрацией дубликатов одной плоскости."""
    unique_segs: List[PlaneSegment] = []
    for seg in segments:
        is_duplicate = False
        for kept in unique_segs:
            ang = dihedral_angle_deg(seg.normal, kept.normal)
            dist = abs(float(np.dot(kept.normal, seg.centroid) + kept.d))
            if ang < 10.0 and dist < 0.15:
                is_duplicate = True
                break
        if not is_duplicate:
            unique_segs.append(seg)

    top_segs = unique_segs[:expected_planes]
    recall = min(len(top_segs) / max(expected_planes, 1), 1.0)

    pred_angles = []
    for i in range(len(top_segs)):
        for j in range(i + 1, len(top_segs)):
            pred_angles.append(dihedral_angle_deg(top_segs[i].normal, top_segs[j].normal))

    angle_errors = []
    available = pred_angles.copy()
    for gt_ang in gt_angles_deg:
        gt_acute = min(gt_ang, 180.0 - gt_ang)
        if not available:
            angle_errors.append(90.0)
            continue
        diffs = [abs(a - gt_acute) for a in available]
        best_i = int(np.argmin(diffs))
        angle_errors.append(diffs[best_i])
        available.pop(best_i)

    mean_angle_err = float(np.mean(angle_errors)) if angle_errors else 0.0
    max_angle_err = float(np.max(angle_errors)) if angle_errors else 0.0
    mean_rms_cm = round(float(np.mean([s.rms for s in top_segs]) * 100.0), 2) if top_segs else np.nan
    max_rms_cm = round(float(np.max([s.rms for s in top_segs]) * 100.0), 2) if top_segs else np.nan
    covered_pts = sum(len(s.indices) for s in segments)
    coverage_pct = (covered_pts / max(total_points, 1)) * 100.0

    return {
        "total_segments": len(segments),
        "unique_planes": len(unique_segs),
        "duplicates": len(segments) - len(unique_segs),
        "planes_found": len(top_segs),
        "recall": round(recall, 3),
        "angle_err_deg": round(mean_angle_err, 2),
        "max_angle_err_deg": round(max_angle_err, 2),
        "rms_cm": mean_rms_cm,
        "max_rms_cm": max_rms_cm,
        "coverage_pct": round(coverage_pct, 1),
    }


def save_colored_planes(
    pcd: o3d.geometry.PointCloud,
    segments: List[PlaneSegment],
    out_path: str,
) -> None:
    """Сохраняет раскрашенное облако плоскостей (серые точки = не распознано)."""
    palette = np.array([
        [0.90, 0.22, 0.21],  # красный
        [0.12, 0.53, 0.90],  # синий
        [0.26, 0.63, 0.28],  # зелёный
        [0.98, 0.75, 0.18],  # жёлтый
        [0.56, 0.14, 0.67],  # фиолетовый
        [0.00, 0.67, 0.76],  # бирюзовый
        [0.96, 0.49, 0.00],  # оранжевый
        [0.55, 0.43, 0.39],  # коричневый
        [0.91, 0.12, 0.39],  # малиновый
        [0.49, 0.70, 0.26],  # салатовый
    ])
    colors = np.full((len(pcd.points), 3), 0.75)
    for i, seg in enumerate(segments):
        colors[seg.indices] = palette[i % len(palette)]

    vis_pcd = o3d.geometry.PointCloud(pcd)
    vis_pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(out_path, vis_pcd)


def _fmt_cell(val) -> str:
    return "—" if pd.isna(val) else str(val)


def df_to_markdown(frame: pd.DataFrame) -> str:
    """Чистый Markdown без зависимости от пакета tabulate."""
    cols = [str(c) for c in frame.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in frame.iterrows():
        vals = [_fmt_cell(row[c]).replace("|", "\\|") for c in frame.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def build_comparison_reports(df: pd.DataFrame, out_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Строит сводку разниц (кто хуже и на сколько), средние итоги, HTML и Markdown отчёты."""
    delta_rows = []
    for scene, grp in df.groupby("Сцена", sort=False):
        r_rows = grp[grp["Алгоритм"] == "Sequential RANSAC"]
        rg_rows = grp[grp["Алгоритм"] == "Region Growing"]
        if r_rows.empty or rg_rows.empty:
            continue
        r = r_rows.iloc[0]
        rg = rg_rows.iloc[0]

        rec_diff = r["Полнота (Recall)"] - rg["Полнота (Recall)"]
        ang_diff = rg["Угл. ошибка ср. (°)"] - r["Угл. ошибка ср. (°)"]
        cov_diff = r["Покрытие (%)"] - rg["Покрытие (%)"]
        speedup = rg["Время (с)"] / max(r["Время (с)"], 1e-6)

        r_rms = r["RMS ср. (см)"]
        rg_rms = rg["RMS ср. (см)"]
        if pd.isna(r_rms) and pd.isna(rg_rms):
            rms_str = "нет плоскостей"
        elif pd.isna(rg_rms):
            rms_str = f"RANSAC ({r_rms:.2f} см; RG ничего не нашёл)"
        elif pd.isna(r_rms):
            rms_str = f"RG ({rg_rms:.2f} см; RANSAC ничего не нашёл)"
        else:
            rms_diff = rg_rms - r_rms
            if rms_diff > 0.05:
                rms_str = f"RANSAC лучше на {rms_diff:.2f} см"
            elif rms_diff < -0.05:
                rms_str = f"RG лучше на {-rms_diff:.2f} см"
            else:
                rms_str = "≈ равны"

        r_score, rg_score = 0, 0
        if rec_diff > 0.01:
            r_score += 2
        elif rec_diff < -0.01:
            rg_score += 2
        if ang_diff > 0.2:
            r_score += 1
        elif ang_diff < -0.2:
            rg_score += 1
        if cov_diff > 3.0:
            r_score += 1
        elif cov_diff < -3.0:
            rg_score += 1
        if speedup > 1.2:
            r_score += 1
        elif speedup < 0.8:
            rg_score += 1

        winner = (
            "Sequential RANSAC" if r_score > rg_score
            else ("Region Growing" if rg_score > r_score else "Паритет")
        )

        if ang_diff > 0.05:
            ang_str = f"RANSAC точнее на {ang_diff:.2f}°"
        elif ang_diff < -0.05:
            ang_str = f"RG точнее на {-ang_diff:.2f}°"
        else:
            ang_str = "≈ равны"

        if cov_diff > 0.5:
            cov_str = f"RANSAC выше на +{cov_diff:.1f} п.п. ({r['Покрытие (%)']:.1f}% vs {rg['Покрытие (%)']:.1f}%)"
        elif cov_diff < -0.5:
            cov_str = f"RG выше на +{-cov_diff:.1f} п.п. ({rg['Покрытие (%)']:.1f}% vs {r['Покрытие (%)']:.1f}%)"
        else:
            cov_str = f"≈ равны ({r['Покрытие (%)']:.1f}%)"

        speed_str = (
            f"RANSAC быстрее в {speedup:.1f}× ({r['Время (с)']:.3f} с vs {rg['Время (с)']:.3f} с)"
            if speedup >= 1.0
            else f"RG быстрее в {1.0 / max(speedup, 1e-6):.1f}× ({rg['Время (с)']:.3f} с vs {r['Время (с)']:.3f} с)"
        )

        delta_rows.append({
            "Сцена": scene,
            "Полнота (RANSAC vs RG)": f"{r['Полнота (Recall)']:.2f} vs {rg['Полнота (Recall)']:.2f} ({rec_diff:+.2f})",
            "Угловая точность": ang_str,
            "RMS (ровность)": rms_str,
            "Покрытие облака": cov_str,
            "Скорость работы": speed_str,
            "Лидер на сцене": winner,
        })

    delta_df = pd.DataFrame(delta_rows)

    summary_rows = []
    for alg, grp in df.groupby("Алгоритм", sort=False):
        passed = int((grp["Допуск (≥0.80 и ≤5°)"] == "ДА").sum())
        mean_rms = grp["RMS ср. (см)"].dropna().mean()
        summary_rows.append({
            "Алгоритм": alg,
            "Сцен в допуске": f"{passed} / {len(grp)}",
            "Ср. полнота": round(float(grp["Полнота (Recall)"].mean()), 3),
            "Ср. угл. ошибка (°)": round(float(grp["Угл. ошибка ср. (°)"].mean()), 2),
            "Ср. RMS (см)": round(float(mean_rms), 2) if not pd.isna(mean_rms) else np.nan,
            "Ср. покрытие (%)": round(float(grp["Покрытие (%)"].mean()), 1),
            "Сумм. время (с)": round(float(grp["Время (с)"].sum()), 3),
            "Ср. дубликатов": round(float(grp["Дубликатов"].mean()), 1),
        })
    summary_df = pd.DataFrame(summary_rows)

    takeaway = ""
    if len(summary_df) == 2:
        s_r = summary_df[summary_df["Алгоритм"] == "Sequential RANSAC"].iloc[0]
        s_rg = summary_df[summary_df["Алгоритм"] == "Region Growing"].iloc[0]
        tot_speed = s_rg["Сумм. время (с)"] / max(s_r["Сумм. время (с)"], 1e-6)
        cov_delta = s_r["Ср. покрытие (%)"] - s_rg["Ср. покрытие (%)"]
        ang_delta = s_rg["Ср. угл. ошибка (°)"] - s_r["Ср. угл. ошибка (°)"]
        if not pd.isna(s_r["Ср. RMS (см)"]) and not pd.isna(s_rg["Ср. RMS (см)"]):
            rms_part = (
                f"и по RMS {s_rg['Ср. RMS (см)'] - s_r['Ср. RMS (см)']:+.2f} см "
                f"({s_r['Ср. RMS (см)']:.2f} см против {s_rg['Ср. RMS (см)']:.2f} см)"
            )
        else:
            rms_part = f"(RMS: RANSAC {_fmt_cell(s_r['Ср. RMS (см)'])} см vs RG {_fmt_cell(s_rg['Ср. RMS (см)'])} см)"
        takeaway = (
            f"В среднем по всем сценам Sequential RANSAC работает быстрее в {tot_speed:.1f}× "
            f"(суммарно {s_r['Сумм. время (с)']:.3f} с против {s_rg['Сумм. время (с)']:.3f} с), "
            f"даёт разницу по покрытию {cov_delta:+.1f} п.п. "
            f"({s_r['Ср. покрытие (%)']:.1f}% против {s_rg['Ср. покрытие (%)']:.1f}%), "
            f"по средней угловой ошибке {ang_delta:+.2f}° "
            f"({s_r['Ср. угл. ошибка (°)']:.2f}° против {s_rg['Ср. угл. ошибка (°)']:.2f}°) "
            f"{rms_part}."
        )

    md_path = os.path.join(out_dir, "comparison_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Сравнение алгоритмов распознавания плоскостей\n\n")
        f.write("## 1. Подробные результаты по сценам\n\n")
        f.write(df_to_markdown(df))
        f.write("\n\n## 2. Прямое сравнение (кто лучше и на сколько)\n\n")
        f.write(df_to_markdown(delta_df))
        f.write("\n\n## 3. Средние итоги по всем сценам\n\n")
        f.write(df_to_markdown(summary_df))
        if takeaway:
            f.write(f"\n\n**Краткий итог:** {takeaway}\n")

    def df_to_html_table(frame: pd.DataFrame, highlight_status: bool = False) -> str:
        headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in frame.columns)
        body_rows = []
        for _, row in frame.iterrows():
            cells = []
            for col in frame.columns:
                val = _fmt_cell(row[col])
                if highlight_status and col == "Допуск (≥0.80 и ≤5°)":
                    cls = "badge-ok" if val == "ДА" else "badge-fail"
                    cells.append(f"<td><span class='{cls}'>{html.escape(val)}</span></td>")
                elif col == "Лидер на сцене":
                    cls = "badge-ransac" if "RANSAC" in val else ("badge-rg" if "Region" in val else "badge-tie")
                    cells.append(f"<td><span class='{cls}'>{html.escape(val)}</span></td>")
                elif col == "Алгоритм":
                    cells.append(f"<td><strong>{html.escape(val)}</strong></td>")
                else:
                    cells.append(f"<td>{html.escape(val)}</td>")
            body_rows.append("<tr>" + "".join(cells) + "</tr>")
        return f"<table><thead><tr>{headers}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"

    html_doc = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Сравнение алгоритмов: RANSAC vs Region Growing</title>
<style>
  body {{ font-family: "Segoe UI", Arial, sans-serif; margin: 28px; background: #f6f8fb; color: #1e293b; }}
  h1 {{ margin-bottom: 6px; font-size: 24px; color: #0f172a; }}
  h2 {{ margin-top: 26px; margin-bottom: 10px; font-size: 18px; color: #1e3a8a; border-left: 4px solid #2563eb; padding-left: 10px; }}
  .subtitle {{ color: #475569; margin-bottom: 20px; font-size: 14px; }}
  .card {{ background: #ffffff; border-radius: 10px; padding: 18px 20px; box-shadow: 0 2px 8px rgba(15,23,42,0.06); margin-bottom: 18px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th {{ background: #1e293b; color: #ffffff; text-align: left; padding: 10px 12px; font-weight: 600; white-space: nowrap; }}
  td {{ padding: 9px 12px; border-bottom: 1px solid #e2e8f0; vertical-align: middle; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .badge-ok {{ background: #dcfce7; color: #166534; padding: 3px 9px; border-radius: 999px; font-weight: 700; font-size: 12px; }}
  .badge-fail {{ background: #fee2e2; color: #991b1b; padding: 3px 9px; border-radius: 999px; font-weight: 700; font-size: 12px; }}
  .badge-ransac {{ background: #dbeafe; color: #1d4ed8; padding: 3px 9px; border-radius: 999px; font-weight: 700; font-size: 12px; }}
  .badge-rg {{ background: #f3e8ff; color: #6b21a8; padding: 3px 9px; border-radius: 999px; font-weight: 700; font-size: 12px; }}
  .badge-tie {{ background: #e2e8f0; color: #334155; padding: 3px 9px; border-radius: 999px; font-weight: 700; font-size: 12px; }}
  .summary-box {{ background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 8px; padding: 14px 16px; margin-top: 14px; line-height: 1.55; }}
  .legend {{ font-size: 13px; color: #334155; line-height: 1.6; }}
  .legend li {{ margin-bottom: 4px; }}
</style>
</head>
<body>
  <h1>Бенчмарк выделения плоскостей: Sequential RANSAC vs Region Growing</h1>
  <div class="subtitle">Единый интерфейс PlaneDetector · Одинаковая предобработка (voxel = 3 см) · Зафиксированные параметры на всех сценах</div>

  <div class="card">
    <h2>1. Подробные результаты по сценам</h2>
    {df_to_html_table(df, highlight_status=True)}
  </div>

  <div class="card">
    <h2>2. Прямое сравнение: кто лучше и на сколько</h2>
    {df_to_html_table(delta_df)}
  </div>

  <div class="card">
    <h2>3. Средние показатели по всем сценам</h2>
    {df_to_html_table(summary_df)}
    <div class="summary-box"><strong>Автоматический вывод:</strong> {html.escape(takeaway)}</div>
  </div>

  <div class="card legend">
    <h2>Как читать столбцы таблицы</h2>
    <ul>
      <li><strong>Уникальные / Ожид. и Дубликаты:</strong> показывает, сколько реальных разных плоскостей найдено и на сколько лишних осколков алгоритм раздробил одни и те же стены/пол.</li>
      <li><strong>Полнота (Recall):</strong> доля найденных уникальных главных плоскостей от эталона (цель: <strong>≥ 0.80</strong>).</li>
      <li><strong>Угл. ошибка ср. / макс. (°):</strong> отклонение углов между найденными плоскостями от ручного эталона (цель: <strong>≤ 5.0°</strong>).</li>
      <li><strong>RMS ср. / макс. (см):</strong> разброс точек вокруг аппроксимирующей плоскости (меньше = ровнее и чище).</li>
      <li><strong>Покрытие (%):</strong> доля точек облака, вошедших в найденные плоскости (100% минус неразмеченная «серая» часть).</li>
      <li><strong>Время (с) и тыс. т/с:</strong> вычислительная скорость алгоритма на одном и том же облаке.</li>
    </ul>
  </div>
</body>
</html>
"""
    html_path = os.path.join(out_dir, "comparison_report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_doc)

    return delta_df, summary_df


def generate_demo_scenes(out_dir: str = str(DEMO_DIR)) -> Dict[str, dict]:
    """Создаёт 3 синтетические сцены для мгновенной проверки пайплайна."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    def make_rect(n, u_range, v_range, axis_const, val, noise=0.005):
        u = rng.uniform(*u_range, n)
        v = rng.uniform(*v_range, n)
        c = np.full(n, val) + rng.normal(0, noise, n)
        if axis_const == "x":
            return np.column_stack([c, u, v])
        if axis_const == "y":
            return np.column_stack([u, c, v])
        return np.column_stack([u, v, c])

    s1 = np.vstack([
        make_rect(4000, (0, 2.5), (0, 2.6), "x", 0.0),
        make_rect(4000, (0, 2.5), (0, 2.6), "y", 0.0),
        make_rect(4000, (0, 2.5), (0, 2.5), "z", 0.0),
    ])
    s2 = np.vstack([
        make_rect(4500, (0, 4.0), (0, 2.7), "x", 0.0),
        make_rect(4500, (0, 4.0), (0, 2.7), "x", 1.6),
        make_rect(4000, (0, 1.6), (0, 4.0), "z", 0.0),
        make_rect(4000, (0, 1.6), (0, 4.0), "z", 2.7),
    ])
    clutter = rng.uniform([0.2, 0.2, 0.0], [2.8, 2.8, 1.5], (1200, 3))
    s3 = np.vstack([
        make_rect(4500, (0, 3.0), (0, 2.6), "x", 0.0, noise=0.008),
        make_rect(4500, (0, 3.0), (0, 2.6), "y", 0.0, noise=0.008),
        make_rect(4500, (0, 3.0), (0, 3.0), "z", 0.0, noise=0.008),
        make_rect(2000, (0.8, 2.0), (0.8, 1.6), "z", 0.75, noise=0.006),
        make_rect(2000, (0.1, 1.2), (0.0, 2.0), "y", 0.55, noise=0.006),
        clutter,
    ])

    scenes = {}
    configs = [
        ("1_corner", s1, 3, [90.0, 90.0, 90.0]),
        ("2_corridor", s2, 4, [0.0, 90.0, 90.0, 90.0, 90.0, 0.0]),
        ("3_room_furniture", s3, 5, [90.0, 90.0, 90.0, 0.0, 0.0]),
    ]
    for name, pts, exp_n, gt_ang in configs:
        path = os.path.join(out_dir, f"{name}.ply")
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        o3d.io.write_point_cloud(path, pcd)
        scenes[name] = {
            "path": path,
            "scale": 1.0,
            "expected_planes": exp_n,
            "gt_angles_deg": gt_ang,
        }
    return scenes


# --- КОНФИГУРАЦИЯ ТВОИХ РЕАЛЬНЫХ СЦЕН ---
REAL_SCENES = {
    "1_Corner": {
        "path": "03_clouds_ply/corner.ply",
        "scale": 0.10370139,  # реальная_длина_в_метрах / длина_в_облаке
        "expected_planes": 4,  # стена 1, стена 2, пол, дверь
        "gt_angles_deg": [91.7, 88.8, 134.6],  # Стена А-Б (91.7°), Стена А-Пол (88.8°), Дверь-Стена (134.6°)
    },
    "2_Corridor": {
        "path": "03_clouds_ply/corridor.ply",
        "scale": 1.42176356,
        "expected_planes": 4,  # левая стена, правая стена, пол, потолок (или торец)
        "gt_angles_deg": [91.55, 94.7],
    },
    "3_Tables_room": {
        "path": "03_clouds_ply/Tables.ply",
        "scale": 1.190185752,
        "expected_planes": 7,  # 2 стены, пол, потолок, верх столов, шкаф, бок столов
        "gt_angles_deg": [89.45, 90.3, 88.45],  # стена-пол, столешница-стена, боковина-пол
    },
    "4_116_room": {
        "path": "03_clouds_ply/116_room.ply",
        "scale": 1.190185752,
        "expected_planes": 6,  # 3 стены, пол, столы верх, сидения, дверь
        "gt_angles_deg": [
            88.3,   # парта <-> пол (88.0 / 88.6)
            91.8,   # стена с дверью <-> стена с картинами (92.0 / 91.6)
            90.05,  # верх парты <-> сидение (90.0 / 90.1)
        ],
    },
}


def run_benchmark(scenes: Dict[str, dict], out_dir: str = str(RESULTS_DIR)) -> None:
    os.makedirs(out_dir, exist_ok=True)

    # Зафиксированные параметры обоих алгоритмов (строго одинаковые для всех сцен)
    detectors: List[PlaneDetector] = [
        SequentialRANSACDetector(
            distance_threshold=0.04,
            ransac_n=3,
            num_iterations=2000,
            min_points=300,
            max_planes=10,
        ),
        RegionGrowingDetector(
            k_normal=45,
            k_grow=16,
            angle_threshold_deg=15.0,
            curvature_threshold=0.08,
            min_points=300,
            max_planes=10,
        ),
    ]

    rows = []
    for scene_name, cfg in scenes.items():
        cloud_path = Path(cfg["path"])
        if not cloud_path.is_absolute():
            cloud_path = PROJECT_ROOT / cloud_path
        if not cloud_path.exists():
            print(f"[ПРОПУСК] Файл не найден: {cloud_path}")
            continue

        raw_pcd = o3d.io.read_point_cloud(str(cloud_path))
        pcd = preprocess_cloud(raw_pcd, scale=cfg["scale"], voxel_size=0.03)
        n_pts = len(pcd.points)
        pts = np.asarray(pcd.points)
        ext = np.percentile(pts, 98, axis=0) - np.percentile(pts, 2, axis=0)
        print(
            f"\n=== Сцена: {scene_name} | точек: {n_pts} | "
            f"габариты (м): {ext[0]:.2f} x {ext[1]:.2f} x {ext[2]:.2f} ==="
        )

        for det in detectors:
            segments, elapsed = det.detect(pcd)
            m = evaluate_predictions(
                segments=segments,
                expected_planes=cfg["expected_planes"],
                gt_angles_deg=cfg["gt_angles_deg"],
                total_points=n_pts,
            )

            out_ply = os.path.join(
                out_dir, f"{scene_name}_{det.name.replace(' ', '_')}.ply"
            )
            save_colored_planes(pcd, segments, out_ply)

            passed = "ДА" if (m["recall"] >= 0.80 and m["angle_err_deg"] <= 5.0) else "НЕТ"
            kpts_per_sec = round((n_pts / 1000.0) / max(elapsed, 1e-6), 1)

            row = {
                "Сцена": scene_name,
                "Точек": n_pts,
                "Алгоритм": det.name,
                "Уникальные / Ожид.": f"{m['planes_found']} / {cfg['expected_planes']}",
                "Всего сегментов": m["total_segments"],
                "Дубликатов": m["duplicates"],
                "Полнота (Recall)": m["recall"],
                "Угл. ошибка ср. (°)": m["angle_err_deg"],
                "Угл. ошибка макс. (°)": m["max_angle_err_deg"],
                "RMS ср. (см)": m["rms_cm"],
                "RMS макс. (см)": m["max_rms_cm"],
                "Покрытие (%)": m["coverage_pct"],
                "Время (с)": round(elapsed, 3),
                "Скорость (тыс. т/с)": kpts_per_sec,
                "Допуск (≥0.80 и ≤5°)": passed,
            }
            rows.append(row)
            rms_txt = f"{m['rms_cm']:.2f} см" if not pd.isna(m["rms_cm"]) else "—"
            print(
                f"  {det.name:18s} | Уник: {m['planes_found']}/{cfg['expected_planes']} "
                f"(всего {m['total_segments']}, дубл. {m['duplicates']}) | "
                f"Полнота: {m['recall']:.2f} | Угол: {m['angle_err_deg']:.2f}° | "
                f"RMS: {rms_txt} | Покрытие: {m['coverage_pct']:.1f}% | "
                f"Время: {elapsed:.3f} с | Допуск: {passed}"
            )

    if rows:
        df = pd.DataFrame(rows)
        csv_path = os.path.join(out_dir, "comparison_table.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        delta_df, summary_df = build_comparison_reports(df, out_dir)

        print("\n=== 1. ПОДРОБНАЯ ТАБЛИЦА ===")
        print(df.to_string(index=False))
        print("\n=== 2. КТО ЛУЧШЕ И НА СКОЛЬКО ===")
        print(delta_df.to_string(index=False))
        print("\n=== 3. СРЕДНИЕ ПО ВСЕМ СЦЕНАМ ===")
        print(summary_df.to_string(index=False))
        print(
            f"\nГотово! Открой отчёт в браузере:\n"
            f"  -> {os.path.join(out_dir, 'comparison_report.html')}\n"
            f"Также сохранены comparison_report.md и comparison_table.csv в папке {out_dir}/"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Прогон на синтетических сценах")
    parser.add_argument("--out-dir", type=str, default=str(RESULTS_DIR), help="Папка для сохранения результатов")
    args = parser.parse_args()

    scenes_to_run = generate_demo_scenes() if args.demo else REAL_SCENES
    run_benchmark(scenes_to_run, out_dir=args.out_dir)
