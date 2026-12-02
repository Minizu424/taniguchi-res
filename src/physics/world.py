"""M3 physics: 物理演算のデータ型（design.md 3.3、DES-009）。

T-031 では Pose と PhysicsConfig のみを定義する。
"""

from dataclasses import dataclass


@dataclass
class Pose:
    """オブジェクトの位置・角度（REQ-007）。

    x, y: 重心のワールド座標（px）
    angle_deg: 角度（度）。右回りが正
    """

    x: float
    y: float
    angle_deg: float


@dataclass
class PhysicsConfig:
    """物理演算の設定値（REQ-007, REQ-008）。M4 の config が持ち、M3 に渡す。"""

    gravity: float = 900.0  # px/秒²（AC-007-1）
    density: float = 1.0  # AC-007-4
    friction: float = 0.7  # AC-007-5
    elasticity: float = 0.1  # AC-007-5
    settle_speed: float = 2.0  # px/秒（AC-008-2）
    settle_angular_speed_deg: float = 1.0  # 度/秒（AC-008-2）
    settle_duration: float = 2.0  # 秒（AC-008-2）
    floor_y: float = 700.0  # 床の上面のワールド y（AC-008-5）
    base_rect: tuple[float, float, float, float] = (390.0, 550.0, 500.0, 150.0)  # x, y(上面), 幅, 高さ（AC-008-11）
    step_dt: float = 1 / 120  # 物理演算の固定時間刻み（秒、NFR-002）
