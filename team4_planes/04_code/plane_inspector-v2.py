"""
Интерактивный 3D-инспектор плоскостей и углов для цветных .ply облаков из results/.

Запуск из командной строки (примеры):
    python plane_inspector.py
    python plane_inspector.py results/3_furniture_Sequential_RANSAC.ply --expected 5 --gt 90 90 90 0 0
    python plane_inspector.py results/2_corridor_Sequential_RANSAC.ply --expected 4 --gt 95 94

Если запустить без аргументов, скрипт найдёт все .ply в папке results/,
автоматически подтянет эталонные углы из plane_benchmark_2.py (или plane_benchmark.py)
и откроет интерактивный 3D-просмотрщик в браузере (работает полностью офлайн).
"""

import argparse
import ast
import json
import os
import sys
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "05_results"


# Та же палитра, что используется в save_colored_planes() в plane_benchmark_2.py
PALETTE_INFO = [
    ("Красный",    [0.90, 0.22, 0.21], "#e63835"),
    ("Синий",      [0.12, 0.53, 0.90], "#1f87e6"),
    ("Зелёный",    [0.26, 0.63, 0.28], "#42a147"),
    ("Жёлтый",     [0.98, 0.75, 0.18], "#f5b800"),
    ("Фиолетовый", [0.56, 0.14, 0.67], "#9c27b0"),
    ("Бирюзовый",  [0.00, 0.67, 0.76], "#00acc1"),
    ("Оранжевый",  [0.96, 0.49, 0.00], "#f57c00"),
    ("Коричневый", [0.55, 0.43, 0.39], "#8d6e63"),
    ("Малиновый",  [0.91, 0.12, 0.39], "#e91e63"),
    ("Салатовый",  [0.49, 0.70, 0.26], "#7cb342"),
]
GRAY_RGB = np.array([0.75, 0.75, 0.75], dtype=float)


def fit_plane_svd(points: np.ndarray) -> Tuple[np.ndarray, float, float, np.ndarray]:
    """Точная аппроксимация плоскости методом PCA/SVD и расчёт RMS (в метрах)."""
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


def dihedral_angle_deg(n1: np.ndarray, n2: np.ndarray) -> float:
    """Острый/прямой двугранный угол между двумя плоскостями в градусах [0, 90]."""
    cos_val = np.clip(abs(float(np.dot(n1, n2))), 0.0, 1.0)
    return float(np.degrees(np.arccos(cos_val)))


def extract_planes_from_colored_ply(
    points: np.ndarray,
    colors: np.ndarray,
    min_points: int = 30,
) -> Tuple[List[dict], np.ndarray]:
    """Восстанавливает плоскости из раскрашенного .ply по цветам палитры."""
    if len(colors) != len(points) or len(points) == 0:
        raise ValueError("Облако не содержит цветов точек. Укажите раскрашенный .ply из папки results/.")

    # Приводим цвета к [0, 1], если вдруг пришли в [0, 255]
    cols = colors.astype(float)
    if cols.max() > 1.5:
        cols = cols / 255.0

    # Определяем несегментированные серые точки
    gray_dist = np.linalg.norm(cols - GRAY_RGB[None, :], axis=1)
    gray_mask = gray_dist < 0.06

    palette_rgb = np.array([p[1] for p in PALETTE_INFO], dtype=float)
    assigned_mask = gray_mask.copy()
    recovered: List[dict] = []

    # 1. Ищем плоскости по известной палитре в точном исходном порядке (0..9)
    for idx, (cname, rgb, hex_col) in enumerate(PALETTE_INFO):
        dists = np.linalg.norm(cols - rgb, axis=1)
        mask = (~assigned_mask) & (dists < 0.09)
        cnt = int(mask.sum())
        if cnt >= min_points:
            assigned_mask |= mask
            pts = points[mask]
            normal, d, rms, centroid = fit_plane_svd(pts)
            recovered.append({
                "orig_order": idx,
                "color_name": cname,
                "hex": hex_col,
                "rgb": [round(float(x), 3) for x in rgb],
                "indices": np.where(mask)[0],
                "count": cnt,
                "normal": normal,
                "d": d,
                "rms_cm": round(rms * 100.0, 2),
                "centroid": centroid,
            })

    # 2. Если остались цветные точки с нестандартной палитрой — группируем автоматически
    leftover = np.where(~assigned_mask)[0]
    if len(leftover) >= min_points:
        q = (np.clip(cols[leftover], 0.0, 1.0) * 16).astype(int)
        uniq_q, inv = np.unique(q, axis=0, return_inverse=True)
        for u_i in range(len(uniq_q)):
            sub_idx = leftover[inv == u_i]
            if len(sub_idx) < min_points:
                continue
            mean_rgb = cols[sub_idx].mean(axis=0)
            hex_col = "#{:02x}{:02x}{:02x}".format(
                int(round(mean_rgb[0] * 255)),
                int(round(mean_rgb[1] * 255)),
                int(round(mean_rgb[2] * 255)),
            )
            pts = points[sub_idx]
            normal, d, rms, centroid = fit_plane_svd(pts)
            recovered.append({
                "orig_order": 100 + u_i,
                "color_name": f"Цвет {hex_col}",
                "hex": hex_col,
                "rgb": [round(float(x), 3) for x in mean_rgb],
                "indices": sub_idx,
                "count": int(len(sub_idx)),
                "normal": normal,
                "d": d,
                "rms_cm": round(rms * 100.0, 2),
                "centroid": centroid,
            })

    # Нумеруем плоскости с 1 для удобного отображения
    for i, seg in enumerate(recovered):
        seg["id"] = i + 1

    return recovered, np.where(gray_mask)[0]


def analyze_planes_and_gt(
    planes: List[dict],
    expected_planes: int,
    gt_angles_deg: List[float],
    total_points: int,
) -> dict:
    """Повторяет логику evaluate_predictions() с сохранением всех сопоставленных пар."""
    unique_segs: List[dict] = []
    for seg in planes:
        dup_of = None
        for kept in unique_segs:
            ang = dihedral_angle_deg(seg["normal"], kept["normal"])
            dist = abs(float(np.dot(kept["normal"], seg["centroid"]) + kept["d"]))
            if ang < 10.0 and dist < 0.15:
                dup_of = kept["id"]
                break
        if dup_of is not None:
            seg["role"] = "duplicate"
            seg["duplicate_of"] = dup_of
        else:
            seg["role"] = "unique"
            seg["duplicate_of"] = None
            unique_segs.append(seg)

    top_segs = unique_segs[:expected_planes]
    top_ids = {s["id"] for s in top_segs}
    for seg in unique_segs:
        seg["role"] = "main" if seg["id"] in top_ids else "extra"

    # Попарные углы между главными плоскостями (именно они идут в сверку с эталоном)
    top_pairs = []
    for i in range(len(top_segs)):
        for j in range(i + 1, len(top_segs)):
            a, b = top_segs[i], top_segs[j]
            ang = dihedral_angle_deg(a["normal"], b["normal"])
            dist_ab = abs(float(np.dot(a["normal"], b["centroid"]) + a["d"]))
            top_pairs.append({
                "plane_a": a["id"],
                "plane_b": b["id"],
                "angle": ang,
                "plane_offset_m": dist_ab,
            })

    # Точный жадный матчинг с gt_angles_deg без повторов
    available = top_pairs.copy()
    gt_matches = []
    for idx, gt_raw in enumerate(gt_angles_deg):
        gt_acute = min(float(gt_raw), 180.0 - float(gt_raw))
        if not available:
            gt_matches.append({
                "gt_index": idx + 1,
                "gt_raw": round(float(gt_raw), 2),
                "gt_acute": round(gt_acute, 2),
                "plane_a": None,
                "plane_b": None,
                "found_angle": None,
                "error_deg": 90.0,
                "missing": True,
            })
            continue
        diffs = [abs(p["angle"] - gt_acute) for p in available]
        best_i = int(np.argmin(diffs))
        chosen = available.pop(best_i)
        gt_matches.append({
            "gt_index": idx + 1,
            "gt_raw": round(float(gt_raw), 2),
            "gt_acute": round(gt_acute, 2),
            "plane_a": chosen["plane_a"],
            "plane_b": chosen["plane_b"],
            "found_angle": round(chosen["angle"], 2),
            "error_deg": round(abs(chosen["angle"] - gt_acute), 2),
            "missing": False,
        })

    # Полная матрица углов между ВСЕМИ найденными плоскостями (для ручного клика)
    all_pairs = {}
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            a, b = planes[i], planes[j]
            ang = dihedral_angle_deg(a["normal"], b["normal"])
            off_a = abs(float(np.dot(a["normal"], b["centroid"]) + a["d"]))
            off_b = abs(float(np.dot(b["normal"], a["centroid"]) + b["d"]))
            key = f"{a['id']}-{b['id']}"
            all_pairs[key] = {
                "angle": round(ang, 2),
                "offset_m": round(0.5 * (off_a + off_b), 3),
            }

    recall = min(len(top_segs) / max(expected_planes, 1), 1.0)
    mean_err = float(np.mean([m["error_deg"] for m in gt_matches])) if gt_matches else 0.0
    mean_rms = float(np.mean([s["rms_cm"] for s in top_segs])) if top_segs else None
    covered = sum(s["count"] for s in planes)
    coverage_pct = (covered / max(total_points, 1)) * 100.0

    return {
        "expected_planes": expected_planes,
        "gt_angles_deg": [float(x) for x in gt_angles_deg],
        "unique_count": len(unique_segs),
        "main_count": len(top_segs),
        "duplicate_count": len(planes) - len(unique_segs),
        "recall": round(recall, 3),
        "mean_angle_err": round(mean_err, 2),
        "mean_rms_cm": round(mean_rms, 2) if mean_rms is not None else None,
        "coverage_pct": round(coverage_pct, 1),
        "passed": bool(recall >= 0.80 and mean_err <= 5.0),
        "gt_matches": gt_matches,
        "all_pairs": all_pairs,
    }


def load_scenes_config_from_benchmark() -> Dict[str, dict]:
    """Безопасно считывает REAL_SCENES из plane_benchmark_2.py или plane_benchmark.py (без запуска кода)."""
    candidates = [
        SCRIPT_DIR / "plane_benchmark_2.py",
        SCRIPT_DIR / "plane_benchmark.py",
        Path("plane_benchmark_2.py"),
        Path("plane_benchmark.py"),
    ]
    for fpath in candidates:
        if not fpath.exists():
            continue
        try:
            with fpath.open("r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=str(fpath))
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id == "REAL_SCENES":
                            val = ast.literal_eval(node.value)
                            if isinstance(val, dict):
                                return val
        except Exception:
            pass
    return {}


def guess_scene_cfg(ply_path: str, scenes_cfg: Dict[str, dict]) -> Optional[Tuple[str, dict]]:
    """Подбирает подходящую конфигурацию из REAL_SCENES по имени .ply файла."""
    stem = Path(ply_path).stem.lower()
    for name, cfg in scenes_cfg.items():
        prefix = str(cfg.get("file_prefix", name)).lower()
        if stem.startswith(prefix) or prefix in stem or name.lower() in stem:
            return name, cfg
    return None


def prepare_visualization_payload(
    ply_path: str,
    points: np.ndarray,
    planes: List[dict],
    gray_indices: np.ndarray,
    analysis: dict,
    max_pts_per_plane: int = 2400,
    max_gray_pts: int = 3500,
) -> dict:
    """Готовит компактные данные для офлайн 3D-просмотрщика (расчёты уже выполнены по 100% точек)."""
    rng = np.random.default_rng(42)

    # Центр и масштаб для удобной орбитальной камеры (исходные метры сохраняем в полях)
    center = np.median(points, axis=0)
    dists = np.linalg.norm(points - center, axis=1)
    radius = float(np.percentile(dists, 96)) if len(dists) > 0 else 1.0
    if radius < 1e-6:
        radius = 1.0

    # Выборка точек для плавных 60 FPS в браузере
    vis_xyz: List[float] = []
    vis_pid: List[int] = []  # 0 = серый, 1..N = id плоскости

    if len(gray_indices) > 0:
        if len(gray_indices) > max_gray_pts:
            sel = rng.choice(gray_indices, size=max_gray_pts, replace=False)
        else:
            sel = gray_indices
        norm_pts = (points[sel] - center) / radius
        vis_xyz.extend(np.round(norm_pts, 4).ravel().tolist())
        vis_pid.extend([0] * len(sel))

    planes_meta = []
    for seg in planes:
        idx = seg["indices"]
        if len(idx) > max_pts_per_plane:
            sel = rng.choice(idx, size=max_pts_per_plane, replace=False)
        else:
            sel = idx
        norm_pts = (points[sel] - center) / radius
        vis_xyz.extend(np.round(norm_pts, 4).ravel().tolist())
        vis_pid.extend([seg["id"]] * len(sel))

        c_norm = (seg["centroid"] - center) / radius
        planes_meta.append({
            "id": seg["id"],
            "color_name": seg["color_name"],
            "hex": seg["hex"],
            "count": seg["count"],
            "rms_cm": seg["rms_cm"],
            "role": seg["role"],
            "duplicate_of": seg["duplicate_of"],
            "normal": [round(float(x), 6) for x in seg["normal"]],
            "d": round(float(seg["d"]), 6),
            "centroid_m": [round(float(x), 4) for x in seg["centroid"]],
            "centroid_vis": [round(float(x), 4) for x in c_norm],
        })

    return {
        "title": Path(ply_path).name,
        "total_points": int(len(points)),
        "vis_points": int(len(vis_pid)),
        "scale_radius_m": round(radius, 4),
        "planes": planes_meta,
        "analysis": analysis,
        "vis_xyz": vis_xyz,
        "vis_pid": vis_pid,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>3D-инспектор плоскостей и углов — __TITLE__</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --card: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --bad: #ef4444;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; font-family: "Segoe UI", Arial, sans-serif; background: var(--bg); color: var(--text); }
  .layout { display: flex; width: 100%; height: 100%; }
  .viewport { position: relative; flex: 1; height: 100%; overflow: hidden; background: #0b1120; }
  .viewport.light-bg { background: #f8fafc; }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; }
  canvas:active { cursor: grabbing; }

  .toolbar {
    position: absolute; top: 12px; left: 12px; z-index: 10;
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    background: rgba(15, 23, 42, 0.88); backdrop-filter: blur(6px);
    border: 1px solid var(--border); border-radius: 10px; padding: 8px 12px;
    font-size: 12.5px; color: #e2e8f0;
  }
  .toolbar label { display: flex; align-items: center; gap: 5px; cursor: pointer; user-select: none; }
  .toolbar button {
    background: #1e293b; color: #e2e8f0; border: 1px solid #475569;
    border-radius: 6px; padding: 4px 9px; font-size: 12px; cursor: pointer;
  }
  .toolbar button:hover { background: #334155; }
  .toolbar input[type=range] { width: 70px; accent-color: var(--accent); }

  .hint-bar {
    position: absolute; bottom: 12px; left: 12px; z-index: 10;
    background: rgba(15, 23, 42, 0.84); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 11px; font-size: 12px; color: var(--muted);
  }
  .hint-bar strong { color: #e2e8f0; }

  .tooltip {
    position: absolute; pointer-events: none; z-index: 20; display: none;
    min-width: 240px; max-width: 340px;
    background: rgba(15, 23, 42, 0.95); border: 1px solid #475569;
    border-radius: 10px; padding: 10px 12px; box-shadow: 0 10px 25px rgba(0,0,0,0.45);
    font-size: 12.5px; line-height: 1.45; color: #f1f5f9;
  }
  .tooltip-head { display: flex; align-items: center; gap: 7px; font-weight: 700; margin-bottom: 4px; font-size: 13.5px; }
  .swatch { width: 12px; height: 12px; border-radius: 3px; display: inline-block; flex-shrink: 0; border: 1px solid rgba(255,255,255,0.35); }
  .tt-sub { color: var(--muted); font-size: 11.5px; margin-bottom: 6px; }
  .tt-row { display: flex; justify-content: space-between; gap: 8px; padding: 3px 0; border-top: 1px solid rgba(148,163,184,0.18); font-size: 12px; }

  .sidebar {
    width: 410px; max-width: 44vw; height: 100%; overflow-y: auto;
    background: var(--panel); border-left: 1px solid var(--border); padding: 14px 16px;
    display: flex; flex-direction: column; gap: 14px;
  }
  .header-title { font-size: 15.5px; font-weight: 700; word-break: break-all; margin: 0 0 6px 0; color: #fff; }
  .metrics-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
  .m-box { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .m-label { font-size: 11px; color: var(--muted); }
  .m-val { font-size: 16px; font-weight: 700; margin-top: 2px; }

  .section { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 11px 12px; }
  .section h3 { margin: 0 0 8px 0; font-size: 13.5px; color: #e2e8f0; display: flex; justify-content: space-between; align-items: center; }

  .gt-editor { display: flex; gap: 6px; margin-bottom: 9px; flex-wrap: wrap; align-items: center; font-size: 12px; }
  .gt-editor input {
    background: #0f172a; color: #f8fafc; border: 1px solid #475569;
    border-radius: 6px; padding: 4px 7px; font-size: 12px;
  }
  .gt-editor button {
    background: #2563eb; color: #fff; border: none; border-radius: 6px;
    padding: 5px 10px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .gt-editor button:hover { background: #1d4ed8; }

  table { width: 100%; border-collapse: collapse; font-size: 12.2px; }
  th { text-align: left; color: var(--muted); font-weight: 600; padding: 5px 6px; border-bottom: 1px solid var(--border); font-size: 11.5px; }
  td { padding: 6px 6px; border-bottom: 1px solid rgba(51,65,85,0.6); vertical-align: middle; }
  tr.interactive { cursor: pointer; transition: background 0.12s; }
  tr.interactive:hover { background: rgba(56, 189, 248, 0.14); }
  tr.active-row { background: rgba(56, 189, 248, 0.25) !important; outline: 1px solid var(--accent); }
  tr.hover-linked { background: rgba(56, 189, 248, 0.16); }

  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .b-ok { background: rgba(34,197,94,0.18); color: #4ade80; }
  .b-warn { background: rgba(245,158,11,0.2); color: #fbbf24; }
  .b-bad { background: rgba(239,68,68,0.2); color: #f87171; }
  .b-main { background: rgba(56,189,248,0.2); color: #38bdf8; }
  .b-dup { background: rgba(148,163,184,0.2); color: #cbd5e1; }
  .b-extra { background: rgba(168,85,247,0.2); color: #d8b4fe; }

  .pair-box { font-size: 12.5px; line-height: 1.5; }
  .pair-angle-big { font-size: 24px; font-weight: 800; color: var(--accent); margin: 4px 0; }
  .angle-sketch { display: flex; align-items: center; gap: 12px; margin-top: 6px; }
  .plane-row { display: flex; align-items: center; justify-content: space-between; gap: 6px; padding: 5px 6px; border-radius: 6px; cursor: pointer; font-size: 12.2px; }
  .plane-row:hover { background: rgba(56, 189, 248, 0.14); }
  .plane-row.selected { background: rgba(56, 189, 248, 0.25); outline: 1px solid var(--accent); }
  .plane-left { display: flex; align-items: center; gap: 7px; min-width: 0; }
  .eye-btn { background: transparent; border: none; color: #94a3b8; cursor: pointer; font-size: 13px; padding: 2px 4px; }
  .eye-btn.hidden-plane { opacity: 0.35; }
</style>
</head>
<body>
<div class="layout">
  <div class="viewport" id="viewport">
    <div class="toolbar">
      <label><input type="checkbox" id="chkGray" checked> Серые точки</label>
      <label><input type="checkbox" id="chkDups" checked> Дубликаты</label>
      <label><input type="checkbox" id="chkNormals" checked> Нормали</label>
      <label>Точки: <input type="range" id="rngSize" min="1.2" max="4.5" step="0.3" value="2.2"></label>
      <button id="btnBg">Светлый фон</button>
      <button id="btnFlip" title="Перевернуть облако на 180° (удобно для COLMAP)">⇅ 180°</button>
      <button id="btnRollL" title="Повернуть крен влево на 90° (или клавиша Q)">↺ 90°</button>
      <button id="btnRollR" title="Повернуть крен вправо на 90° (или клавиша E)">↻ 90°</button>
      <button id="btnLevel" title="Поставить выбранную (или самую крупную #1) плоскость горизонтально">Выровнять пол</button>
      <button id="btnReset">Сброс камеры</button>
      <button id="btnClear">Снять выделение</button>
    </div>
    <canvas id="canvas"></canvas>
    <div class="tooltip" id="tooltip"></div>
    <div class="hint-bar">
      <strong>ЛКМ:</strong> свободное 360° вращение · <strong>Alt+ЛКМ / Q, E:</strong> крен · <strong>ПКМ / Shift+ЛКМ:</strong> сдвиг · <strong>Колесо:</strong> зум ·
      <strong>Клик по 2 плоскостям:</strong> угол
    </div>
  </div>

  <div class="sidebar">
    <div>
      <div class="header-title" id="docTitle"></div>
      <div class="metrics-grid" id="metricsGrid"></div>
    </div>

    <div class="section">
      <h3>
        <span>Сравнение с эталоном (GT)</span>
        <span style="font-size:11px;color:#94a3b8;font-weight:400;">наведи или кликни</span>
      </h3>
      <div class="gt-editor">
        <span>Ожид.:</span>
        <input id="inpExpected" type="number" min="1" max="15" style="width:48px;">
        <span>GT (°):</span>
        <input id="inpGt" type="text" style="flex:1;min-width:110px;" placeholder="90, 90, 0">
        <button id="btnRecalc">Пересчитать</button>
      </div>
      <table>
        <thead>
          <tr><th>#</th><th>Пара плоскостей</th><th>Найд.</th><th>Эталон</th><th>Ошибка Δ</th></tr>
        </thead>
        <tbody id="gtTableBody"></tbody>
      </table>
    </div>

    <div class="section">
      <h3>
        <span>Активная пара (инспектор угла)</span>
        <span style="font-size:11px;color:#94a3b8;font-weight:400;" id="pairModeHint">кликни 2 плоскости</span>
      </h3>
      <div class="pair-box" id="pairInspector">
        Наведите на строку в таблице эталонов выше или кликните по двум любым плоскостям в 3D, чтобы увидеть точный угол и подсветку.
      </div>
    </div>

    <div class="section">
      <h3>
        <span>Найденные плоскости</span>
        <span style="font-size:11px;color:#94a3b8;font-weight:400;" id="planesCountLabel"></span>
      </h3>
      <div id="planesList"></div>
    </div>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;

// --- Состояние ---
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const viewport = document.getElementById("viewport");
const tooltip = document.getElementById("tooltip");

const N = DATA.vis_points;
const XYZ = new Float32Array(DATA.vis_xyz);
const PID = new Int16Array(DATA.vis_pid);
const projX = new Float32Array(N);
const projY = new Float32Array(N);
const projZ = new Float32Array(N);
const projVis = new Uint8Array(N);

const planeMap = new Map();
DATA.planes.forEach(p => planeMap.set(p.id, p));

let analysis = DATA.analysis;
let hiddenPlanes = new Set();
let showGray = true;
let showDups = true;
let showNormals = true;
let lightBg = false;
let ptSize = 2.2;

// --- Кватернионы для свободного 360° вращения без ограничений и gimbal lock ---
function qMul(a, b) {
  return [
    a[3]*b[0] + a[0]*b[3] + a[1]*b[2] - a[2]*b[1],
    a[3]*b[1] - a[0]*b[2] + a[1]*b[3] + a[2]*b[0],
    a[3]*b[2] + a[0]*b[1] - a[1]*b[0] + a[2]*b[3],
    a[3]*b[3] - a[0]*b[0] - a[1]*b[1] - a[2]*b[2]
  ];
}
function qNorm(q) {
  const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0]/l, q[1]/l, q[2]/l, q[3]/l];
}
function qFromAxisAngle(ax, ay, az, rad) {
  const l = Math.hypot(ax, ay, az) || 1;
  const half = rad * 0.5;
  const s = Math.sin(half) / l;
  return [ax * s, ay * s, az * s, Math.cos(half)];
}
function qToMat3(q) {
  const [x, y, z, w] = q;
  const xx = x*x, yy = y*y, zz = z*z;
  const xy = x*y, xz = x*z, yz = y*z;
  const wx = w*x, wy = w*y, wz = w*z;
  return [
    1 - 2*(yy + zz), 2*(xy - wz),     2*(xz + wy),
    2*(xy + wz),     1 - 2*(xx + zz), 2*(yz - wx),
    2*(xz - wy),     2*(yz + wx),     1 - 2*(xx + yy)
  ];
}
function qFromVectors(ux, uy, uz, vx, vy, vz) {
  const ul = Math.hypot(ux, uy, uz) || 1;
  const vl = Math.hypot(vx, vy, vz) || 1;
  const ax = ux/ul, ay = uy/ul, az = uz/ul;
  const bx = vx/vl, by = vy/vl, bz = vz/vl;
  const d = ax*bx + ay*by + az*bz;
  if (d > 0.999999) return [0, 0, 0, 1];
  if (d < -0.999999) {
    // 180° вокруг перпендикулярной оси
    let ox = 1, oy = 0, oz = 0;
    if (Math.abs(ax) > 0.9) { ox = 0; oy = 1; oz = 0; }
    const cx = ay*oz - az*oy, cy = az*ox - ax*oz, cz = ax*oy - ay*ox;
    return qFromAxisAngle(cx, cy, cz, Math.PI);
  }
  const cx = ay*bz - az*by, cy = az*bx - ax*bz, cz = ax*by - ay*bx;
  return qNorm([cx, cy, cz, 1 + d]);
}
function makeDefaultQuat() {
  // В COLMAP ось Y обычно смотрит вниз — сразу переворачиваем на 180° по X и слегка наклоняем
  const qFlip = qFromAxisAngle(1, 0, 0, Math.PI);
  const qTilt = qFromAxisAngle(1, 0, 0, 0.38);
  const qYaw  = qFromAxisAngle(0, 1, 0, 0.55);
  return qNorm(qMul(qTilt, qMul(qYaw, qFlip)));
}

// Камера (кватернион: абсолютная свобода вращения на 360° по всем осям)
let cam = { q: makeDefaultQuat(), dist: 2.8, panX: 0, panY: 0 };
let isDragging = false;
let dragMode = "orbit";
let dragStart = { x: 0, y: 0 };
let movedDuringDrag = false;

// Интерактивное выделение
let hoveredPlaneId = null;      // наведение курсора на плоскость в 3D или в списке
let hoveredPair = null;         // {a, b, gtMatch} при наведении на строку таблицы GT
let pinnedPair = null;          // {a, b, gtMatch} при клике на строку таблицы или выборе 2 плоскостей
let selectedFirstPlane = null;  // первая кликнутая плоскость в 3D

// --- Математика ---
function dot3(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
function dihedralAngleDeg(n1, n2) {
  const c = Math.min(1.0, Math.max(0.0, Math.abs(dot3(n1, n2))));
  return Math.acos(c) * 180.0 / Math.PI;
}

function getPairInfo(idA, idB) {
  const a = Math.min(idA, idB), b = Math.max(idA, idB);
  const key = `${a}-${b}`;
  const raw = analysis.all_pairs[key];
  let gtMatch = null;
  for (const m of analysis.gt_matches) {
    if (!m.missing && ((m.plane_a === a && m.plane_b === b) || (m.plane_a === b && m.plane_b === a))) {
      gtMatch = m;
      break;
    }
  }
  return { a, b, angle: raw ? raw.angle : 0, offset_m: raw ? raw.offset_m : 0, gtMatch };
}

function recomputeAnalysis(expectedPlanes, gtAngles) {
  const unique = [];
  for (const seg of DATA.planes) {
    let dupOf = null;
    for (const kept of unique) {
      const ang = dihedralAngleDeg(seg.normal, kept.normal);
      const dist = Math.abs(dot3(kept.normal, seg.centroid_m) + kept.d);
      if (ang < 10.0 && dist < 0.15) { dupOf = kept.id; break; }
    }
    if (dupOf !== null) {
      seg.role = "duplicate";
      seg.duplicate_of = dupOf;
    } else {
      seg.role = "unique";
      seg.duplicate_of = null;
      unique.push(seg);
    }
  }
  const topSegs = unique.slice(0, expectedPlanes);
  const topIds = new Set(topSegs.map(s => s.id));
  for (const s of unique) s.role = topIds.has(s.id) ? "main" : "extra";

  const topPairs = [];
  for (let i = 0; i < topSegs.length; i++) {
    for (let j = i + 1; j < topSegs.length; j++) {
      const a = topSegs[i], b = topSegs[j];
      topPairs.push({ plane_a: a.id, plane_b: b.id, angle: dihedralAngleDeg(a.normal, b.normal) });
    }
  }

  const avail = topPairs.slice();
  const matches = [];
  gtAngles.forEach((gtRaw, idx) => {
    const gtAcute = Math.min(gtRaw, 180.0 - gtRaw);
    if (avail.length === 0) {
      matches.push({ gt_index: idx + 1, gt_raw: +gtRaw.toFixed(2), gt_acute: +gtAcute.toFixed(2), plane_a: null, plane_b: null, found_angle: null, error_deg: 90.0, missing: true });
      return;
    }
    let bestI = 0, bestDiff = Infinity;
    for (let k = 0; k < avail.length; k++) {
      const diff = Math.abs(avail[k].angle - gtAcute);
      if (diff < bestDiff) { bestDiff = diff; bestI = k; }
    }
    const ch = avail.splice(bestI, 1)[0];
    matches.push({
      gt_index: idx + 1,
      gt_raw: +gtRaw.toFixed(2),
      gt_acute: +gtAcute.toFixed(2),
      plane_a: ch.plane_a,
      plane_b: ch.plane_b,
      found_angle: +ch.angle.toFixed(2),
      error_deg: +Math.abs(ch.angle - gtAcute).toFixed(2),
      missing: false
    });
  });

  const recall = Math.min(topSegs.length / Math.max(expectedPlanes, 1), 1.0);
  const meanErr = matches.length ? matches.reduce((s, m) => s + m.error_deg, 0) / matches.length : 0.0;
  const meanRms = topSegs.length ? topSegs.reduce((s, p) => s + p.rms_cm, 0) / topSegs.length : null;

  analysis = {
    ...analysis,
    expected_planes: expectedPlanes,
    gt_angles_deg: gtAngles,
    unique_count: unique.length,
    main_count: topSegs.length,
    duplicate_count: DATA.planes.length - unique.length,
    recall: +recall.toFixed(3),
    mean_angle_err: +meanErr.toFixed(2),
    mean_rms_cm: meanRms !== null ? +meanRms.toFixed(2) : null,
    passed: recall >= 0.80 && meanErr <= 5.0,
    gt_matches: matches
  };
  pinnedPair = null;
  hoveredPair = null;
  renderUI();
  draw();
}

// --- Проекция 3D -> 2D через матрицу вращения кватерниона ---
function projectPoint(x, y, z, w, h, fov, m) {
  const vx = m[0]*x + m[1]*y + m[2]*z;
  const vy = m[3]*x + m[4]*y + m[5]*z;
  const vz = m[6]*x + m[7]*y + m[8]*z;
  const cz = vz + cam.dist;
  if (cz < 0.08) return null;
  return {
    sx: w * 0.5 + cam.panX + (vx / cz) * fov,
    sy: h * 0.5 + cam.panY - (vy / cz) * fov,
    cz
  };
}

function drawAxesGizmo(w, h, m) {
  const cx = w - 54, cy = h - 58, r = 30;
  ctx.save();
  ctx.fillStyle = lightBg ? "rgba(255,255,255,0.82)" : "rgba(15,23,42,0.78)";
  ctx.strokeStyle = lightBg ? "#cbd5e1" : "#334155";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, r + 12, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  const axes = [
    { label: "X", col: "#ef4444", vx: m[0], vy: m[3], vz: m[6] },
    { label: "Y", col: "#22c55e", vx: m[1], vy: m[4], vz: m[7] },
    { label: "Z", col: "#3b82f6", vx: m[2], vy: m[5], vz: m[8] },
  ];
  axes.sort((a, b) => b.vz - a.vz);
  ctx.font = "700 11px 'Segoe UI', Arial, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const ax of axes) {
    const ex = cx + ax.vx * r;
    const ey = cy - ax.vy * r;
    ctx.strokeStyle = ax.col;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(ex, ey);
    ctx.stroke();
    ctx.fillStyle = ax.col;
    ctx.fillText(ax.label, cx + ax.vx * (r + 8), cy - ax.vy * (r + 8));
  }
  ctx.restore();
}

function getActivePair() {
  if (hoveredPair) return hoveredPair;
  if (selectedFirstPlane && hoveredPlaneId && hoveredPlaneId !== selectedFirstPlane) {
    return getPairInfo(selectedFirstPlane, hoveredPlaneId);
  }
  if (pinnedPair) return pinnedPair;
  return null;
}

function drawArrow2D(x1, y1, x2, y2, color, width = 2.4) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  const ang = Math.atan2(y2 - y1, x2 - x1);
  const head = 8;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - head * Math.cos(ang - 0.42), y2 - head * Math.sin(ang - 0.42));
  ctx.lineTo(x2 - head * Math.cos(ang + 0.42), y2 - head * Math.sin(ang + 0.42));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawPill(x, y, lines, borderColor) {
  ctx.save();
  ctx.font = "600 12.5px 'Segoe UI', Arial, sans-serif";
  let maxW = 0;
  for (const l of lines) maxW = Math.max(maxW, ctx.measureText(l).width);
  const padX = 10, padY = 6, lh = 17;
  const boxW = maxW + padX * 2;
  const boxH = lines.length * lh + padY * 2;
  const bx = x - boxW / 2, by = y - boxH / 2;

  ctx.fillStyle = "rgba(15, 23, 42, 0.93)";
  ctx.strokeStyle = borderColor || "#38bdf8";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.roundRect(bx, by, boxW, boxH, 8);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#f8fafc";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  lines.forEach((l, i) => {
    ctx.fillText(l, x, by + padY + lh * (i + 0.5));
  });
  ctx.restore();
}

function draw() {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const fov = Math.min(w, h) * 1.15;
  const m = qToMat3(cam.q);
  const m0 = m[0], m1 = m[1], m2 = m[2];
  const m3 = m[3], m4 = m[4], m5 = m[5];
  const m6 = m[6], m7 = m[7], m8 = m[8];

  // Определяем, какие плоскости сейчас в фокусе
  const activePair = getActivePair();
  const focusSet = new Set();
  if (activePair) {
    focusSet.add(activePair.a);
    focusSet.add(activePair.b);
  } else if (hoveredPlaneId) {
    focusSet.add(hoveredPlaneId);
  } else if (selectedFirstPlane) {
    focusSet.add(selectedFirstPlane);
  }
  const hasFocus = focusSet.size > 0;

  // Группируем точки по слоям отрисовки (серые -> приглушённые -> обычные -> подсвеченные)
  const buckets = new Map();
  for (const p of DATA.planes) buckets.set(p.id, []);
  const grayBucket = [];

  for (let i = 0; i < N; i++) {
    const pid = PID[i];
    if (pid === 0) {
      if (!showGray) { projVis[i] = 0; continue; }
    } else {
      const pm = planeMap.get(pid);
      if (!pm || hiddenPlanes.has(pid) || (!showDups && pm.role === "duplicate")) {
        projVis[i] = 0;
        continue;
      }
    }
    const x = XYZ[i*3], y = XYZ[i*3 + 1], z = XYZ[i*3 + 2];
    const vx = m0*x + m1*y + m2*z;
    const vy = m3*x + m4*y + m5*z;
    const vz = m6*x + m7*y + m8*z;
    const cz = vz + cam.dist;
    if (cz < 0.08) { projVis[i] = 0; continue; }
    const sx = w * 0.5 + cam.panX + (vx / cz) * fov;
    const sy_ = h * 0.5 + cam.panY - (vy / cz) * fov;
    if (sx < -20 || sx > w + 20 || sy_ < -20 || sy_ > h + 20) { projVis[i] = 0; continue; }

    projX[i] = sx; projY[i] = sy_; projZ[i] = cz; projVis[i] = 1;
    if (pid === 0) grayBucket.push(i);
    else buckets.get(pid).push(i);
  }

  // 1. Серые точки
  if (showGray && grayBucket.length) {
    ctx.fillStyle = lightBg ? "rgba(100,116,139,0.22)" : "rgba(148,163,184,0.16)";
    const s = Math.max(1.0, ptSize * 0.72);
    for (let k = 0; k < grayBucket.length; k++) {
      const idx = grayBucket[k];
      ctx.fillRect(projX[idx], projY[idx], s, s);
    }
  }

  // 2. Невыделенные плоскости
  for (const p of DATA.planes) {
    if (focusSet.has(p.id)) continue;
    const arr = buckets.get(p.id);
    if (!arr || !arr.length) continue;
    ctx.globalAlpha = hasFocus ? 0.14 : (p.role === "duplicate" ? 0.55 : 0.88);
    ctx.fillStyle = p.hex;
    const s = hasFocus ? Math.max(1.2, ptSize * 0.8) : ptSize;
    for (let k = 0; k < arr.length; k++) {
      const idx = arr[k];
      ctx.fillRect(projX[idx], projY[idx], s, s);
    }
  }

  // 3. Подсвеченные плоскости поверх всего
  for (const pid of focusSet) {
    const p = planeMap.get(pid);
    const arr = buckets.get(pid);
    if (!p || !arr || !arr.length) continue;
    ctx.globalAlpha = 1.0;
    ctx.fillStyle = p.hex;
    const s = ptSize + 1.1;
    for (let k = 0; k < arr.length; k++) {
      const idx = arr[k];
      ctx.fillRect(projX[idx] - 0.5, projY[idx] - 0.5, s, s);
    }
  }
  ctx.globalAlpha = 1.0;

  // 4. Нормали и метки центроидов
  const planesForOverlay = hasFocus
    ? DATA.planes.filter(p => focusSet.has(p.id))
    : DATA.planes.filter(p => p.role === "main" && !hiddenPlanes.has(p.id));

  for (const p of planesForOverlay) {
    const c = p.centroid_vis;
    const pc = projectPoint(c[0], c[1], c[2], w, h, fov, m);
    if (!pc) continue;

    if (showNormals || hasFocus) {
      const len = 0.28;
      const tip = [c[0] + p.normal[0]*len, c[1] + p.normal[1]*len, c[2] + p.normal[2]*len];
      const pt = projectPoint(tip[0], tip[1], tip[2], w, h, fov, m);
      if (pt) drawArrow2D(pc.sx, pc.sy, pt.sx, pt.sy, p.hex, hasFocus ? 3.0 : 2.0);
    }

    // Кружок с номером плоскости в центроиде
    ctx.save();
    ctx.fillStyle = p.hex;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = hasFocus ? 2.2 : 1.3;
    ctx.beginPath();
    ctx.arc(pc.sx, pc.sy, hasFocus ? 11 : 9, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.font = "700 11px 'Segoe UI', Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(p.id), pc.sx, pc.sy + 0.5);
    ctx.restore();
  }

  // 5. Связь и плашка угла для активной пары
  if (activePair) {
    const pa = planeMap.get(activePair.a);
    const pb = planeMap.get(activePair.b);
    if (pa && pb) {
      const ca = projectPoint(pa.centroid_vis[0], pa.centroid_vis[1], pa.centroid_vis[2], w, h, fov, m);
      const cb = projectPoint(pb.centroid_vis[0], pb.centroid_vis[1], pb.centroid_vis[2], w, h, fov, m);
      if (ca && cb) {
        ctx.save();
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2.4;
        ctx.setLineDash([7, 5]);
        ctx.beginPath();
        ctx.moveTo(ca.sx, ca.sy);
        ctx.lineTo(cb.sx, cb.sy);
        ctx.stroke();
        ctx.restore();

        const mx = (ca.sx + cb.sx) * 0.5;
        const my = (ca.sy + cb.sy) * 0.5;
        const lines = [`∠ (#${pa.id} ${pa.color_name} ↔ #${pb.id} ${pb.color_name}) = ${activePair.angle.toFixed(2)}°`];
        let bCol = "#38bdf8";
        if (activePair.gtMatch) {
          const m = activePair.gtMatch;
          lines.push(`Эталон #${m.gt_index}: ${m.gt_raw.toFixed(1)}° (привед. ${m.gt_acute.toFixed(1)}°) · Ошибка Δ = ${m.error_deg.toFixed(2)}°`);
          bCol = m.error_deg <= 2.0 ? "#22c55e" : (m.error_deg <= 5.0 ? "#f59e0b" : "#ef4444");
        } else {
          lines.push(activePair.angle < 10 ? `Параллельны · смещение ≈ ${(activePair.offset_m * 100).toFixed(1)} см` : `Пара не участвовала в матчинге эталона`);
        }
        drawPill(mx, my - 18, lines, bCol);
      }
    }
  }

  // 6. Индикатор осей X/Y/Z в углу экрана
  drawAxesGizmo(w, h, m);
}

// --- Hit-test при наведении на 3D-холст ---
function pickPlaneAt(mx, my) {
  let bestId = null;
  let bestZ = Infinity;
  const r = 10;
  for (let i = 0; i < N; i++) {
    if (!projVis[i] || PID[i] === 0) continue;
    const dx = projX[i] - mx;
    if (dx > r || dx < -r) continue;
    const dy = projY[i] - my;
    if (dy > r || dy < -r) continue;
    if (dx*dx + dy*dy <= r*r && projZ[i] < bestZ) {
      bestZ = projZ[i];
      bestId = PID[i];
    }
  }
  return bestId;
}

function updateTooltip(mx, my, pid) {
  if (!pid) {
    tooltip.style.display = "none";
    return;
  }
  const p = planeMap.get(pid);
  if (!p) { tooltip.style.display = "none"; return; }

  const roleTxt = p.role === "main" ? "Главная (в эталоне)" : (p.role === "duplicate" ? `Дубликат плоскости #${p.duplicate_of}` : "Дополнительная");
  let rowsHtml = "";

  if (selectedFirstPlane && selectedFirstPlane !== pid) {
    const info = getPairInfo(selectedFirstPlane, pid);
    const p1 = planeMap.get(selectedFirstPlane);
    rowsHtml += `<div class="tt-row" style="color:#38bdf8;font-weight:700;"><span>До выбранной #${p1.id} (${p1.color_name}):</span><span>${info.angle.toFixed(2)}°</span></div>`;
  }

  const linked = analysis.gt_matches.filter(m => !m.missing && (m.plane_a === pid || m.plane_b === pid));
  if (linked.length) {
    for (const m of linked) {
      const otherId = m.plane_a === pid ? m.plane_b : m.plane_a;
      const other = planeMap.get(otherId);
      const errCol = m.error_deg <= 2 ? "#4ade80" : (m.error_deg <= 5 ? "#fbbf24" : "#f87171");
      rowsHtml += `<div class="tt-row">
        <span>↔ #${other.id} (${other.color_name})</span>
        <span><strong>${m.found_angle.toFixed(2)}°</strong> vs ${m.gt_raw.toFixed(1)}° (<span style="color:${errCol}">Δ ${m.error_deg.toFixed(2)}°</span>)</span>
      </div>`;
    }
  } else {
    rowsHtml += `<div class="tt-row" style="color:#94a3b8;"><span>В сверку GT эта плоскость не попала</span></div>`;
  }

  tooltip.innerHTML = `
    <div class="tooltip-head"><span class="swatch" style="background:${p.hex}"></span>Плоскость #${p.id} (${p.color_name})</div>
    <div class="tt-sub">${roleTxt} · ${p.count.toLocaleString("ru-RU")} точек · RMS: ${p.rms_cm.toFixed(2)} см</div>
    ${rowsHtml}
  `;
  tooltip.style.display = "block";
  const tw = tooltip.offsetWidth, th = tooltip.offsetHeight;
  let tx = mx + 16, ty = my + 16;
  if (tx + tw > viewport.clientWidth - 10) tx = mx - tw - 16;
  if (ty + th > viewport.clientHeight - 10) ty = my - th - 16;
  tooltip.style.left = Math.max(8, tx) + "px";
  tooltip.style.top = Math.max(8, ty) + "px";
}

// --- Боковая панель ---
function renderPairInspector() {
  const box = document.getElementById("pairInspector");
  const pair = getActivePair();
  if (!pair) {
    if (selectedFirstPlane) {
      const p1 = planeMap.get(selectedFirstPlane);
      box.innerHTML = `Выбрана плоскость <strong>#${p1.id} (${p1.color_name})</strong>. Наведите или кликните по второй плоскости в 3D, чтобы измерить угол между ними.`;
    } else {
      box.innerHTML = `Наведите на строку в таблице эталонов выше или кликните по двум любым плоскостям в 3D, чтобы увидеть точный угол и подсветку.`;
    }
    return;
  }
  const pa = planeMap.get(pair.a);
  const pb = planeMap.get(pair.b);
  const rad = pair.angle * Math.PI / 180;
  const x2 = 42 + 32 * Math.cos(rad);
  const y2 = 46 - 32 * Math.sin(rad);
  const svg = `<svg width="86" height="58" viewBox="0 0 86 58" style="background:#0f172a;border-radius:7px;border:1px solid #334155;flex-shrink:0;">
    <line x1="12" y1="46" x2="74" y2="46" stroke="${pa.hex}" stroke-width="3" stroke-linecap="round"/>
    <line x1="42" y1="46" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${pb.hex}" stroke-width="3" stroke-linecap="round"/>
    <path d="M 60 46 A 18 18 0 0 0 ${(42 + 18*Math.cos(rad)).toFixed(1)} ${(46 - 18*Math.sin(rad)).toFixed(1)}" fill="none" stroke="#38bdf8" stroke-width="1.8"/>
  </svg>`;

  let gtBlock = `<div style="color:#94a3b8;margin-top:4px;">Эта пара не сопоставлялась с эталоном GT.</div>`;
  if (pair.gtMatch) {
    const m = pair.gtMatch;
    const cls = m.error_deg <= 2 ? "b-ok" : (m.error_deg <= 5 ? "b-warn" : "b-bad");
    gtBlock = `<div style="margin-top:5px;">
      Сравнение с <strong>Эталоном #${m.gt_index}</strong>: <strong>${m.gt_raw.toFixed(1)}°</strong> (острый: ${m.gt_acute.toFixed(1)}°)<br>
      Отклонение: <span class="badge ${cls}">Δ = ${m.error_deg.toFixed(2)}°</span>
    </div>`;
  }
  const offsetTxt = pair.angle < 10.0
    ? `<div style="color:#cbd5e1;font-size:12px;margin-top:3px;">Плоскости почти параллельны · расстояние ≈ <strong>${(pair.offset_m * 100).toFixed(1)} см</strong> (${pair.offset_m.toFixed(3)} м)</div>`
    : "";

  box.innerHTML = `
    <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
      <span class="swatch" style="background:${pa.hex}"></span><strong>#${pa.id} ${pa.color_name}</strong>
      <span style="color:#94a3b8;">↔</span>
      <span class="swatch" style="background:${pb.hex}"></span><strong>#${pb.id} ${pb.color_name}</strong>
    </div>
    <div class="angle-sketch">
      ${svg}
      <div>
        <div style="font-size:11px;color:#94a3b8;">Найденный двугранный угол</div>
        <div class="pair-angle-big">${pair.angle.toFixed(2)}°</div>
      </div>
    </div>
    ${gtBlock}
    ${offsetTxt}
  `;
}

function renderUI() {
  document.getElementById("docTitle").textContent = DATA.title;
  document.getElementById("inpExpected").value = analysis.expected_planes;
  document.getElementById("inpGt").value = analysis.gt_angles_deg.join(", ");

  const passBadge = analysis.passed
    ? `<span class="badge b-ok">ДОПУСК: ДА</span>`
    : `<span class="badge b-bad">ДОПУСК: НЕТ</span>`;
  document.getElementById("metricsGrid").innerHTML = `
    <div class="m-box"><div class="m-label">Полнота (уник. / ожид.)</div><div class="m-val">${analysis.recall.toFixed(2)} <span style="font-size:12px;color:#94a3b8;">(${analysis.main_count}/${analysis.expected_planes})</span></div></div>
    <div class="m-box"><div class="m-label">Ср. угловая ошибка</div><div class="m-val">${analysis.mean_angle_err.toFixed(2)}°</div></div>
    <div class="m-box"><div class="m-label">Ср. RMS / Покрытие</div><div class="m-val">${analysis.mean_rms_cm !== null ? analysis.mean_rms_cm.toFixed(2) + " см" : "—"} <span style="font-size:12px;color:#94a3b8;">· ${analysis.coverage_pct}%</span></div></div>
    <div class="m-box"><div class="m-label">Статус (≥0.80 и ≤5°)</div><div class="m-val">${passBadge}</div></div>
  `;

  // Таблица GT
  const tbody = document.getElementById("gtTableBody");
  tbody.innerHTML = "";
  analysis.gt_matches.forEach((m) => {
    const tr = document.createElement("tr");
    const isActive = pinnedPair && !m.missing &&
      ((pinnedPair.a === m.plane_a && pinnedPair.b === m.plane_b) || (pinnedPair.a === m.plane_b && pinnedPair.b === m.plane_a));
    const isLinkedHover = hoveredPlaneId && !m.missing && (m.plane_a === hoveredPlaneId || m.plane_b === hoveredPlaneId);

    if (!m.missing) tr.classList.add("interactive");
    if (isActive) tr.classList.add("active-row");
    else if (isLinkedHover) tr.classList.add("hover-linked");

    if (m.missing) {
      tr.innerHTML = `<td>${m.gt_index}</td><td style="color:#f87171;">не найдена пара</td><td>—</td><td>${m.gt_raw.toFixed(1)}°</td><td><span class="badge b-bad">90.0°</span></td>`;
    } else {
      const pa = planeMap.get(m.plane_a), pb = planeMap.get(m.plane_b);
      const cls = m.error_deg <= 2 ? "b-ok" : (m.error_deg <= 5 ? "b-warn" : "b-bad");
      tr.innerHTML = `
        <td>${m.gt_index}</td>
        <td>
          <span class="swatch" style="background:${pa.hex};vertical-align:middle;"></span> #${pa.id}
          ↔
          <span class="swatch" style="background:${pb.hex};vertical-align:middle;"></span> #${pb.id}
        </td>
        <td><strong>${m.found_angle.toFixed(2)}°</strong></td>
        <td>${m.gt_raw.toFixed(1)}°</td>
        <td><span class="badge ${cls}">${m.error_deg.toFixed(2)}°</span></td>
      `;
      tr.addEventListener("mouseenter", () => {
        hoveredPair = getPairInfo(m.plane_a, m.plane_b);
        renderPairInspector();
        draw();
      });
      tr.addEventListener("mouseleave", () => {
        hoveredPair = null;
        renderPairInspector();
        draw();
      });
      tr.addEventListener("click", () => {
        const info = getPairInfo(m.plane_a, m.plane_b);
        if (pinnedPair && pinnedPair.a === info.a && pinnedPair.b === info.b) {
          pinnedPair = null;
        } else {
          pinnedPair = info;
          selectedFirstPlane = null;
        }
        renderUI();
        draw();
      });
    }
    tbody.appendChild(tr);
  });

  // Список плоскостей
  document.getElementById("planesCountLabel").textContent = `${DATA.planes.length} шт. (дубл.: ${analysis.duplicate_count})`;
  const list = document.getElementById("planesList");
  list.innerHTML = "";
  for (const p of DATA.planes) {
    const row = document.createElement("div");
    row.className = "plane-row";
    if (selectedFirstPlane === p.id || hoveredPlaneId === p.id) row.classList.add("selected");
    const rBadge = p.role === "main"
      ? `<span class="badge b-main">Главная</span>`
      : (p.role === "duplicate" ? `<span class="badge b-dup">Дубль #${p.duplicate_of}</span>` : `<span class="badge b-extra">Доп.</span>`);
    const isHidden = hiddenPlanes.has(p.id);
    row.innerHTML = `
      <div class="plane-left">
        <span class="swatch" style="background:${p.hex}"></span>
        <span><strong>#${p.id} ${p.color_name}</strong> <span style="color:#94a3b8;font-size:11px;">(${p.count.toLocaleString("ru-RU")} т., RMS ${p.rms_cm} см)</span></span>
      </div>
      <div style="display:flex;align-items:center;gap:4px;">
        ${rBadge}
        <button class="eye-btn ${isHidden ? 'hidden-plane' : ''}" title="Показать/скрыть">👁</button>
      </div>
    `;
    row.querySelector(".eye-btn").addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (hiddenPlanes.has(p.id)) hiddenPlanes.delete(p.id);
      else hiddenPlanes.add(p.id);
      renderUI();
      draw();
    });
    row.addEventListener("mouseenter", () => {
      hoveredPlaneId = p.id;
      renderPairInspector();
      draw();
    });
    row.addEventListener("mouseleave", () => {
      hoveredPlaneId = null;
      renderPairInspector();
      draw();
    });
    row.addEventListener("click", () => handlePlaneClick(p.id));
    list.appendChild(row);
  }

  renderPairInspector();
}

function handlePlaneClick(pid) {
  if (!pid) {
    selectedFirstPlane = null;
    pinnedPair = null;
  } else if (!selectedFirstPlane) {
    selectedFirstPlane = pid;
    pinnedPair = null;
  } else if (selectedFirstPlane === pid) {
    selectedFirstPlane = null;
  } else {
    pinnedPair = getPairInfo(selectedFirstPlane, pid);
    selectedFirstPlane = null;
  }
  renderUI();
  draw();
}

// --- События мыши и кнопок ---
canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("mousedown", e => {
  isDragging = true;
  movedDuringDrag = false;
  if (e.button === 2 || e.shiftKey) dragMode = "pan";
  else if (e.altKey || e.button === 1) dragMode = "roll";
  else dragMode = "orbit";
  dragStart = { x: e.clientX, y: e.clientY };
});
window.addEventListener("mouseup", e => {
  if (!isDragging) return;
  isDragging = false;
  if (!movedDuringDrag && e.target === canvas && e.button === 0) {
    const rect = canvas.getBoundingClientRect();
    const pid = pickPlaneAt(e.clientX - rect.left, e.clientY - rect.top);
    handlePlaneClick(pid);
  }
});
window.addEventListener("mousemove", e => {
  if (isDragging) {
    const dx = e.clientX - dragStart.x;
    const dy = e.clientY - dragStart.y;
    if (Math.abs(dx) > 3 || Math.abs(dy) > 3) movedDuringDrag = true;
    dragStart = { x: e.clientX, y: e.clientY };
    if (dragMode === "orbit") {
      // Свободное инкрементальное 360° вращение в координатах экрана (без ограничений и gimbal lock)
      const qY = qFromAxisAngle(0, 1, 0, -dx * 0.008);
      const qX = qFromAxisAngle(1, 0, 0, -dy * 0.008);
      cam.q = qNorm(qMul(qMul(qX, qY), cam.q));
    } else if (dragMode === "roll") {
      const qZ = qFromAxisAngle(0, 0, 1, -dx * 0.01);
      cam.q = qNorm(qMul(qZ, cam.q));
    } else {
      cam.panX += dx;
      cam.panY += dy;
    }
    tooltip.style.display = "none";
    draw();
    return;
  }
  if (e.target === canvas) {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const pid = pickPlaneAt(mx, my);
    if (pid !== hoveredPlaneId) {
      hoveredPlaneId = pid;
      renderUI();
      draw();
    }
    updateTooltip(mx, my, pid);
  }
});
canvas.addEventListener("mouseleave", () => {
  if (hoveredPlaneId !== null) {
    hoveredPlaneId = null;
    renderUI();
    draw();
  }
  tooltip.style.display = "none";
});
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  const factor = e.deltaY > 0 ? 1.12 : 0.89;
  cam.dist = Math.max(0.45, Math.min(12.0, cam.dist * factor));
  draw();
}, { passive: false });

document.getElementById("chkGray").addEventListener("change", e => { showGray = e.target.checked; draw(); });
document.getElementById("chkDups").addEventListener("change", e => { showDups = e.target.checked; draw(); });
document.getElementById("chkNormals").addEventListener("change", e => { showNormals = e.target.checked; draw(); });
document.getElementById("rngSize").addEventListener("input", e => { ptSize = parseFloat(e.target.value); draw(); });
document.getElementById("btnBg").addEventListener("click", e => {
  lightBg = !lightBg;
  viewport.classList.toggle("light-bg", lightBg);
  e.target.textContent = lightBg ? "Тёмный фон" : "Светлый фон";
  draw();
});
document.getElementById("btnFlip").addEventListener("click", () => {
  const qFlip = qFromAxisAngle(0, 0, 1, Math.PI);
  cam.q = qNorm(qMul(qFlip, cam.q));
  draw();
});
document.getElementById("btnRollL").addEventListener("click", () => {
  const qR = qFromAxisAngle(0, 0, 1, Math.PI * 0.5);
  cam.q = qNorm(qMul(qR, cam.q));
  draw();
});
document.getElementById("btnRollR").addEventListener("click", () => {
  const qR = qFromAxisAngle(0, 0, 1, -Math.PI * 0.5);
  cam.q = qNorm(qMul(qR, cam.q));
  draw();
});
document.getElementById("btnLevel").addEventListener("click", () => {
  // Ставит выбранную плоскость (или самую крупную #1) строго горизонтально
  const targetId = selectedFirstPlane || (pinnedPair ? pinnedPair.a : (DATA.planes.length ? DATA.planes[0].id : null));
  const p = targetId ? planeMap.get(targetId) : null;
  if (!p) return;
  const m = qToMat3(cam.q);
  // Текущая нормаль плоскости в координатах экрана
  let nx = m[0]*p.normal[0] + m[1]*p.normal[1] + m[2]*p.normal[2];
  let ny = m[3]*p.normal[0] + m[4]*p.normal[1] + m[5]*p.normal[2];
  let nz = m[6]*p.normal[0] + m[7]*p.normal[1] + m[8]*p.normal[2];
  // Разворачиваем в ближайшую сторону вверх (+Y), чтобы не кувыркать зря
  if (ny < 0) { nx = -nx; ny = -ny; nz = -nz; }
  const qAlign = qFromVectors(nx, ny, nz, 0, 1, 0);
  const qTilt = qFromAxisAngle(1, 0, 0, 0.32); // лёгкий наклон, чтобы видеть пол в перспективе
  cam.q = qNorm(qMul(qTilt, qMul(qAlign, cam.q)));
  cam.panX = 0; cam.panY = 0;
  draw();
});
document.getElementById("btnReset").addEventListener("click", () => {
  cam = { q: makeDefaultQuat(), dist: 2.8, panX: 0, panY: 0 };
  draw();
});
document.getElementById("btnClear").addEventListener("click", () => {
  selectedFirstPlane = null;
  pinnedPair = null;
  hoveredPair = null;
  renderUI();
  draw();
});
document.getElementById("btnRecalc").addEventListener("click", () => {
  const exp = Math.max(1, parseInt(document.getElementById("inpExpected").value, 10) || 3);
  const rawTxt = document.getElementById("inpGt").value;
  const parsed = rawTxt.split(/[\s,;]+/).map(s => parseFloat(s)).filter(x => !Number.isNaN(x));
  recomputeAnalysis(exp, parsed);
});
window.addEventListener("keydown", e => {
  if (document.activeElement && document.activeElement.tagName === "INPUT") return;
  if (e.key === "Escape") {
    selectedFirstPlane = null; pinnedPair = null; hoveredPair = null;
    renderUI(); draw();
  } else if (e.key === "q" || e.key === "Q" || e.key === "й" || e.key === "Й") {
    cam.q = qNorm(qMul(qFromAxisAngle(0, 0, 1, 0.08), cam.q));
    draw();
  } else if (e.key === "e" || e.key === "E" || e.key === "у" || e.key === "У") {
    cam.q = qNorm(qMul(qFromAxisAngle(0, 0, 1, -0.08), cam.q));
    draw();
  } else if (e.key === "r" || e.key === "R" || e.key === "к" || e.key === "К") {
    cam = { q: makeDefaultQuat(), dist: 2.8, panX: 0, panY: 0 };
    draw();
  }
});
window.addEventListener("resize", draw);

renderUI();
draw();
</script>
</body>
</html>
"""


def build_inspector_html(
    ply_path: str,
    expected_planes: int,
    gt_angles_deg: List[float],
    out_html: Optional[str] = None,
) -> str:
    """Строит офлайн HTML-инспектор для указанного цветного .ply и возвращает путь к файлу."""
    pcd = o3d.io.read_point_cloud(ply_path)
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)

    planes, gray_indices = extract_planes_from_colored_ply(points, colors)
    analysis = analyze_planes_and_gt(
        planes=planes,
        expected_planes=expected_planes,
        gt_angles_deg=gt_angles_deg,
        total_points=len(points),
    )
    payload = prepare_visualization_payload(
        ply_path=ply_path,
        points=points,
        planes=planes,
        gray_indices=gray_indices,
        analysis=analysis,
    )

    if out_html is None:
        p = Path(ply_path)
        out_html = str(p.with_name(p.stem + "_inspector.html"))

    html_content = (
        HTML_TEMPLATE
        .replace("__TITLE__", payload["title"])
        .replace("__DATA_JSON__", json.dumps(payload, ensure_ascii=False))
    )
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"\n=== Инспектор для {Path(ply_path).name} ===")
    print(f"Найдено цветных плоскостей: {len(planes)} (уникальных: {analysis['unique_count']}, дубликатов: {analysis['duplicate_count']})")
    for m in analysis["gt_matches"]:
        if m["missing"]:
            print(f"  Эталон #{m['gt_index']} ({m['gt_raw']}°): ПАРА НЕ НАЙДЕНА (штраф 90°)")
        else:
            pa = next(x for x in planes if x["id"] == m["plane_a"])
            pb = next(x for x in planes if x["id"] == m["plane_b"])
            print(
                f"  Эталон #{m['gt_index']} ({m['gt_raw']}° -> {m['gt_acute']}°): "
                f"#{pa['id']} ({pa['color_name']}) <-> #{pb['id']} ({pb['color_name']}) | "
                f"Найден: {m['found_angle']:.2f}° | Ошибка: {m['error_deg']:.2f}°"
            )
    print(f"HTML-инспектор сохранён: {out_html}")
    return out_html


def interactive_picker() -> None:
    """Если скрипт запущен без аргументов — предлагает выбрать .ply из 05_results/."""
    res_dir = RESULTS_DIR
    ply_files = sorted(res_dir.glob("*.ply")) if res_dir.exists() else []
    if not ply_files:
        print(f"В папке {res_dir} не найдено .ply файлов.")
        print("Запустите так: python plane_inspector-v2.py путь_к_облаку.ply --expected 4 --gt 90 90 0")
        sys.exit(1)

    scenes_cfg = load_scenes_config_from_benchmark()
    print(f"\nДоступные раскрашенные облака в {res_dir}:")
    for idx, f in enumerate(ply_files, 1):
        match = guess_scene_cfg(str(f), scenes_cfg)
        hint = f" [эталон из кода: {match[1]['gt_angles_deg']}]" if match else ""
        print(f"  {idx}. {f.name}{hint}")
    print("  0. Собрать HTML-инспекторы для ВСЕХ файлов сразу")

    choice = input("\nВведите номер (Enter = 1): ").strip() or "1"
    targets = ply_files if choice == "0" else [ply_files[int(choice) - 1]]

    opened = False
    for f in targets:
        match = guess_scene_cfg(str(f), scenes_cfg)
        if match:
            exp = int(match[1].get("expected_planes", 3))
            gt = [float(x) for x in match[1].get("gt_angles_deg", [90.0, 90.0, 90.0])]
        else:
            exp = 4
            gt = [90.0, 90.0, 90.0]
        html_path = build_inspector_html(str(f), expected_planes=exp, gt_angles_deg=gt)
        if not opened:
            webbrowser.open(Path(html_path).resolve().as_uri())
            opened = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Интерактивный 3D-инспектор плоскостей и углов")
    parser.add_argument("ply", nargs="?", help="Путь к раскрашенному .ply из папки results/")
    parser.add_argument("--expected", type=int, default=None, help="Ожидаемое число главных плоскостей")
    parser.add_argument("--gt", type=float, nargs="+", default=None, help="Эталонные углы в градусах (напр.: --gt 90 90 0)")
    parser.add_argument("--no-open", action="store_true", help="Не открывать браузер автоматически")
    args = parser.parse_args()

    if not args.ply:
        interactive_picker()
        return

    ply_path = Path(args.ply)
    if not ply_path.exists():
        for base in (RESULTS_DIR, PROJECT_ROOT):
            candidate = base / args.ply
            if candidate.exists():
                ply_path = candidate
                break

    scenes_cfg = load_scenes_config_from_benchmark()
    match = guess_scene_cfg(str(ply_path), scenes_cfg)
    exp = args.expected if args.expected is not None else (int(match[1]["expected_planes"]) if match else 4)
    gt = args.gt if args.gt is not None else ([float(x) for x in match[1]["gt_angles_deg"]] if match else [90.0, 90.0, 90.0])

    html_path = build_inspector_html(str(ply_path), expected_planes=exp, gt_angles_deg=gt)
    if not args.no_open:
        webbrowser.open(Path(html_path).resolve().as_uri())


if __name__ == "__main__":
    main()
