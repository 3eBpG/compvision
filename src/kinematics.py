import numpy as np
from config import ManipulatorConfig


class ArticulatedManipulator:
    """
    Полноценный 3-звенный сочленённый манипулятор (4 DOF):
      theta1 — поворот основания вокруг оси Z;
      theta2 — наклон подвижного нижнего плеча L1 от вертикали (+Z);
      theta3 — поворот локтя L2 относительно L1;
      theta4 — поворот кисти L3 относительно L2.
    """

    def __init__(self, cfg: ManipulatorConfig) -> None:
        self.cfg = cfg

    def sample_configurations(self, n_samples: int, seed: int = 42) -> np.ndarray:
        """Генерирует равномерные случайные конфигурации [theta1, theta2, theta3, theta4]."""
        rng = np.random.default_rng(seed)
        t1 = rng.uniform(*self.cfg.theta1_limits, size=n_samples)
        t2 = rng.uniform(*self.cfg.theta2_limits, size=n_samples)
        t3 = rng.uniform(*self.cfg.theta3_limits, size=n_samples)
        t4 = rng.uniform(*self.cfg.theta4_limits, size=n_samples)
        return np.column_stack([t1, t2, t3, t4])

    def sample_focused_configurations(
        self,
        target_xyz: np.ndarray,
        n_samples: int,
        seed: int = 123,
    ) -> np.ndarray:
        """
        Прицельный добор конфигураций по азимуту конкретной цели (прямое и обратное
        направление башни ±4°), чтобы находить точную позу захвата без промахов Монте-Карло.
        """
        rng = np.random.default_rng(seed)
        bx, by = self.cfg.base_xy
        az = float(np.arctan2(target_xyz[1] - by, target_xyz[0] - bx))

        half = n_samples // 2
        # Половина — башня смотрит на цель; половина — развернута на 180° (отклонённое назад плечо)
        az_forward = az + rng.uniform(-np.deg2rad(4.0), np.deg2rad(4.0), size=half)
        az_reverse = az + np.pi + rng.uniform(-np.deg2rad(4.0), np.deg2rad(4.0), size=n_samples - half)
        t1 = np.arctan2(np.sin(np.concatenate([az_forward, az_reverse])),
                        np.cos(np.concatenate([az_forward, az_reverse])))

        # Учитываем ограничения theta1
        t1 = np.clip(t1, *self.cfg.theta1_limits)
        t2 = rng.uniform(*self.cfg.theta2_limits, size=n_samples)
        t3 = rng.uniform(*self.cfg.theta3_limits, size=n_samples)
        t4 = rng.uniform(*self.cfg.theta4_limits, size=n_samples)
        return np.column_stack([t1, t2, t3, t4])

    def forward_kinematics_batch(
        self,
        configs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Векторизованная прямая кинематика для массива конфигураций (N, 4).
        Возвращает координаты всех 4 узлов (p0, p1, p2, p3), каждый размера (N, 3):
          p0 — шарнир в основании;
          p1 — конец подвижного нижнего плеча (L1);
          p2 — конец второго звена / локтя (L2);
          p3 — рабочий орган / кончик схвата (L3).
        """
        t1, t2, t3, t4 = configs[:, 0], configs[:, 1], configs[:, 2], configs[:, 3]
        n = len(configs)
        bx, by = self.cfg.base_xy

        cos1, sin1 = np.cos(t1), np.sin(t1)
        a1 = t2
        a2 = t2 + t3
        a3 = t2 + t3 + t4

        p0 = np.column_stack([
            np.full(n, bx, dtype=np.float64),
            np.full(n, by, dtype=np.float64),
            np.full(n, self.cfg.base_height, dtype=np.float64),
        ])

        r1 = self.cfg.link1_length * np.sin(a1)
        p1 = p0 + np.column_stack([r1 * cos1, r1 * sin1, self.cfg.link1_length * np.cos(a1)])

        r2 = self.cfg.link2_length * np.sin(a2)
        p2 = p1 + np.column_stack([r2 * cos1, r2 * sin1, self.cfg.link2_length * np.cos(a2)])

        r3 = self.cfg.link3_length * np.sin(a3)
        p3 = p2 + np.column_stack([r3 * cos1, r3 * sin1, self.cfg.link3_length * np.cos(a3)])

        return p0, p1, p2, p3

    def forward_kinematics_single(
        self,
        config_rad: tuple[float, float, float, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray([config_rad], dtype=np.float64)
        p0, p1, p2, p3 = self.forward_kinematics_batch(arr)
        return p0[0], p1[0], p2[0], p3[0]

    def calibration_pose_joints(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Возвращает координаты узлов калибровочной позы из config.py."""
        cfg_rad = tuple(float(np.deg2rad(a)) for a in self.cfg.calibration_pose_deg)
        return self.forward_kinematics_single(cfg_rad)
