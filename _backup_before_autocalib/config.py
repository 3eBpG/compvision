from dataclasses import dataclass
from pathlib import Path
import numpy as np


BoxSpec = tuple[tuple[float, float, float], tuple[float, float, float], int]


def make_box(
    x: float,
    y: float,
    z: float,
    dx: float,
    dy: float,
    dz: float,
    n_points: int | None = None,
) -> BoxSpec:
    """Создаёт описание коробки: нижний угол (x, y, z), размеры (dx, dy, dz) в метрах."""
    if n_points is None:
        surface_area = 2.0 * (dx * dy + dx * dz + dy * dz)
        n_points = max(350, int(surface_area * 2200))
    return ((float(x), float(y), float(z)), (float(dx), float(dy), float(dz)), int(n_points))


def make_table(
    x: float,
    y: float,
    width: float,
    depth: float,
    height: float,
    top_thick: float = 0.036,
    leg_size: float = 0.05,
) -> tuple[BoxSpec, ...]:
    """
    Собирает стол из столешницы и 4 ножек в формате VirtualSceneConfig.
    Внутри SCENARIOS распаковывай со звёздочкой: *make_table(...).
    """
    leg_h = max(0.05, height - top_thick)
    top_pts = max(2000, int(width * depth * 5200))
    leg_pts = max(350, int(leg_h * 550))
    return (
        # Столешница (горизонтальная опорная плоскость — выделится через RANSAC)
        make_box(x, y, leg_h, width, depth, top_thick, n_points=top_pts),
        # 4 ножки
        make_box(x, y, 0.0, leg_size, leg_size, leg_h, n_points=leg_pts),
        make_box(x + width - leg_size, y, 0.0, leg_size, leg_size, leg_h, n_points=leg_pts),
        make_box(x, y + depth - leg_size, 0.0, leg_size, leg_size, leg_h, n_points=leg_pts),
        make_box(x + width - leg_size, y + depth - leg_size, 0.0, leg_size, leg_size, leg_h, n_points=leg_pts),
    )


# Именованные сценарии для быстрого переключения через: python main.py --scenario <имя>
SCENARIOS: dict[str, tuple[BoxSpec, ...]] = {
    # 1. Просто 2 крупные коробки без мелких целей
    "two_boxes": (
        make_box(0.32, 0.18, 0.0, 0.36, 0.34, 0.95, n_points=3200),
        make_box(-0.68, -0.42, 0.0, 0.38, 0.42, 1.05, n_points=3200),
    ),
    # 2. Стол + перегородка на столе + 3 небольших целевых предмета на столешнице
    "table_with_targets": (
        *make_table(x=0.38, y=-0.48, width=0.58, depth=0.98, height=0.72),
        # Цель 1: открытая зона стола (SAFE)
        make_box(0.52, -0.32, 0.72, 0.09, 0.09, 0.10, n_points=500),
        # Перегородка / коробка поперёк стола
        make_box(0.42, -0.06, 0.72, 0.44, 0.10, 0.40, n_points=1600),
        # Цель 2: за перегородкой на столе (обход 3-звенной рукой сверху/сбоку)
        make_box(0.56, 0.16, 0.72, 0.09, 0.09, 0.10, n_points=500),
        # Цель 3: на дальнем краю стола (с зазором от задней ножки > 10 см)
        make_box(0.72, 0.28, 0.72, 0.10, 0.10, 0.10, n_points=500),
    ),
    # 3. 2 коробки на полу + 3 цели (показывает статусы SAFE, RISKY/обход, UNREACHABLE)
    "boxes_and_targets": (
        make_box(0.28, 0.18, 0.0, 0.38, 0.35, 1.10, n_points=3400),
        make_box(-0.70, -0.45, 0.0, 0.36, 0.44, 0.95, n_points=3200),
        make_box(0.52, -0.38, 0.82, 0.10, 0.10, 0.10, n_points=500),  # Цель 1: открытая (SAFE)
        make_box(0.32, 0.00, 0.78, 0.09, 0.09, 0.09, n_points=500),   # Цель 2: рядом с коробкой (зазор 9 см)
        make_box(1.35, 0.85, 0.50, 0.10, 0.10, 0.10, n_points=500),   # Цель 3: вне вылета (UNREACHABLE)
    ),
    # 4. Пустой сценарий (только реальный скан)
    "empty": (),
}


@dataclass(frozen=True)
class PathConfig:
    base_dir: Path = Path(__file__).resolve().parent
    obstacles_ply: Path = base_dir / "data" / "raw" / "scene_obstacles.ply"
    stand_ply: Path = base_dir / "data" / "raw" / "stand_only.ply"
    output_dir: Path = base_dir / "data" / "processed"


@dataclass(frozen=True)
class VirtualSceneConfig:
    """Виртуальные объекты, подмешиваемые в сырое облако ДО фильтрации."""
    enabled: bool = True
    scenario: str = "table_with_targets"
    custom_objects: tuple[BoxSpec, ...] = ()
    noise_std_m: float = 0.007        # Гауссов шум поверхности (7 мм)
    outlier_count: int = 120          # Случайные шумовые выбросы в воздухе

    def get_objects(self) -> tuple[BoxSpec, ...]:
        if not self.enabled:
            return ()
        if self.custom_objects:
            return self.custom_objects
        if self.scenario not in SCENARIOS:
            raise ValueError(f"Неизвестный сценарий '{self.scenario}'. Доступны: {list(SCENARIOS)}")
        return SCENARIOS[self.scenario]


@dataclass(frozen=True)
class FilterConfig:
    spherical_filter_enabled: bool = True
    spherical_margin_m: float = 0.25  # Запас сверх 3D-радиуса рабочей зоны (м)
    voxel_size: float = 0.02          # Воксельный даунсэмплинг (2 см)
    sor_neighbors: int = 20           # Число соседей для SOR-фильтра
    sor_std_ratio: float = 1.5        # Порог отсечения выбросов (в сигмах)
    mls_neighbors: int = 15           # Число соседей для MLS-сглаживания


@dataclass(frozen=True)
class PlaneSegmentationConfig:
    """Параметры последовательного RANSAC + SVD (пол + столешницы)."""
    enabled: bool = True
    distance_threshold: float = 0.028      # Допуск плоскости (2.8 см — захватывает плиту столешницы)
    ransac_n: int = 3
    num_iterations: int = 2000
    min_floor_points: int = 300            # Мин. точек для пола
    min_elevated_plane_points: int = 450   # Мин. точек для столешницы / приподнятой опорной плоскости
    max_planes: int = 6                    # Макс. число плоскостей в последовательном RANSAC
    horizontal_angle_deg: float = 15.0     # Макс. отклонение нормали от вертикали
    dedup_angle_deg: float = 10.0          # Порог угла для объединения дублей плоскостей
    dedup_dist_m: float = 0.12             # Порог смещения для объединения дублей
    floor_clearance_m: float = 0.025       # Аналитический зазор звеньев над полом (2.5 см)
    extract_elevated_support_planes: bool = True  # Вычитать столешницы перед DBSCAN (сохраняя их в Occupancy)


@dataclass(frozen=True)
class ObjectDetectionConfig:
    """Параметры DBSCAN-кластеризации и OBB-классификации объектов."""
    enabled: bool = True
    dbscan_eps: float = 0.07               # Радиус кластеризации DBSCAN (7 см)
    dbscan_min_points: int = 20            # Мин. точек в одном объекте
    max_graspable_extent_m: float = 0.20   # Макс. габарит цели для захвата (20 см)
    min_target_thickness_m: float = 0.03   # Мин. толщина по самой узкой оси (отсев плоских обрезков стен/стола)
    min_object_extent_m: float = 0.03      # Отсев мелкого остаточного мусора (< 3 см)


@dataclass(frozen=True)
class OccupancyConfig:
    voxel_size: float = 0.03               # Размер кубика карты занятости (3 см)
    safety_margin_voxels: int = 1          # Резервный запас (если адаптивный выключен)
    use_adaptive_safety_margin: bool = True
    noise_sigma_multiplier: float = 3.0    # 3 * RMSE для расчёта жёлтой зоны риска


@dataclass(frozen=True)
class ManipulatorConfig:
    """
    Полноценный 3-звенный сочленённый манипулятор (4 DOF):
      theta1 — поворот башни вокруг Z;
      theta2 — наклон подвижного нижнего плеча L1 от вертикали (+Z);
      theta3 — поворот локтя L2 относительно L1;
      theta4 — поворот кисти/схвата L3 относительно L2.
    """
    base_xy: tuple[float, float] = (0.0, 0.0)
    base_height: float = 0.12              # Высота нижнего шарнира над полом (м)
    link1_length: float = 0.85             # Подвижное нижнее плечо L1 (м)
    link2_length: float = 0.65             # Среднее плечо / журавль L2 (м)
    link3_length: float = 0.15             # Кисть / держатель L3 (м)

    theta1_limits: tuple[float, float] = (-np.pi, np.pi)
    theta2_limits: tuple[float, float] = (np.deg2rad(-55), np.deg2rad(55))
    theta3_limits: tuple[float, float] = (np.deg2rad(-125), np.deg2rad(125))
    theta4_limits: tuple[float, float] = (np.deg2rad(-90), np.deg2rad(90))

    # Калибровочная поза (yaw, theta2, theta3, theta4) в градусах для сверки со stand_only.ply
    calibration_pose_deg: tuple[float, float, float, float] = (180.0, 0.0, 45.0, 0.0)
    measured_stand_height_m: float = 1.65

    # Параметры оценки достижимости
    n_samples: int = 35000                 # Глобальный Монте-Карло для карты рабочей зоны
    target_refinement_samples: int = 4000  # Прицельный добор поз по азимуту каждой цели
    link_check_steps: int = 14             # Точек проверки коллизий вдоль каждого звена
    target_grasp_tolerance_m: float = 0.08 # Допуск попадания схвата в центр цели (8 см)

    @property
    def max_reach_m(self) -> float:
        return float(self.link1_length + self.link2_length + self.link3_length)

    @property
    def workspace_center(self) -> tuple[float, float, float]:
        return (self.base_xy[0], self.base_xy[1], self.base_height + 0.35 * self.link1_length)

    @property
    def workspace_bounding_radius_m(self) -> float:
        """Радиус 3D-сферы, гарантированно покрывающей рабочую зону и пол под ней."""
        return float(self.max_reach_m + self.base_height)


@dataclass(frozen=True)
class VisualizationConfig:
    show_workspace_cloud: bool = False     # False = чистый вид (без «каши» из точек), True = показать светофор
    max_cloud_points_per_zone: int = 2500  # Прореживание облака светофора в 3D-окне
    show_calibration_pose: bool = False    # True = фиолетовый 3D-скелет калибровочной позы
