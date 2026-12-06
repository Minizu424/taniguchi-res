"""M3 physics: 重力・衝突の2D物理演算（design.md 3.2・3.3、DES-009）。

- T-031: データ型 Pose と PhysicsConfig
- T-033: PhysicsWorld のコンストラクタ（床と土台）、add_piece、step、poses

座標はワールド座標（y 下向き、重力は +y 方向）。角度は度で、正が右回り。
y 下向きの座標系では、pymunk の角度（ラジアン、数学的に正の回転）と向きが一致する。
"""

import math
from dataclasses import dataclass

import pymunk

from src.shape.piece_shape import PieceShape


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


# 床の左右の端（ワールド x）。画面（0〜1280）の外側まで十分に延ばす（D-07）
FLOOR_X_MIN = -100000.0
FLOOR_X_MAX = 100000.0
# 床の厚さ（px）。上面が floor_y で、下向き（+y）に厚みを持たせる
FLOOR_THICKNESS = 1000.0
# step で「step_dt 以上たまったか」を比べるときの許容誤差（秒）
STEP_EPS = 1e-9


class PhysicsWorld:
    """重力・衝突の2D物理演算の世界（DES-009、REQ-007, REQ-008）。"""

    def __init__(self, config: PhysicsConfig):
        self._config = config
        self._space = pymunk.Space()
        self._space.gravity = (0.0, config.gravity)  # y 下向きなので +y が下（3.2）
        self._bodies: dict[int, pymunk.Body] = {}
        self._next_id = 0
        self._pending_time = 0.0  # まだ進めていない時間（秒）。step で持ち越す
        self._add_floor()
        self._add_base()

    # ---- 床と土台（静的な物体） ----

    def _add_static_box(self, left, top, right, bottom):
        static = self._space.static_body
        box = pymunk.Poly(
            static, [(left, top), (right, top), (right, bottom), (left, bottom)]
        )
        box.friction = self._config.friction  # AC-007-5
        box.elasticity = self._config.elasticity  # AC-007-5
        self._space.add(box)
        return box

    def _add_floor(self):
        """床（上面 y = floor_y）を画面の左右の外側まで延ばして作る（AC-008-5, D-07）。"""
        top = self._config.floor_y
        self._floor = self._add_static_box(
            FLOOR_X_MIN, top, FLOOR_X_MAX, top + FLOOR_THICKNESS
        )

    def _add_base(self):
        """土台を base_rect = (x, 上面 y, 幅, 高さ) から作る（AC-008-11）。"""
        x, top, width, height = self._config.base_rect
        self._base = self._add_static_box(x, top, x + width, top + height)

    # ---- 公開インタフェース ----

    def add_piece(self, shape: PieceShape, pose: Pose) -> int:
        """落下させるオブジェクトを加え、ID を返す（DES-009）。

        頂点数が3未満なら ValueError。
        """
        vertices = shape.vertices
        if vertices is None or len(vertices) < 3:
            raise ValueError("add_piece には頂点数が3以上の形状が必要です")

        body = pymunk.Body()  # 質量・慣性モーメントは形状の密度から計算される
        body.position = (float(pose.x), float(pose.y))
        body.angle = math.radians(pose.angle_deg)

        # 凸多角形への分解は T-039 以降で行う。ここでは頂点列から1つの多角形を作る
        poly = pymunk.Poly(body, [(float(vx), float(vy)) for vx, vy in vertices])
        poly.density = self._config.density  # 質量 = 面積 × density（AC-007-4）
        poly.friction = self._config.friction  # AC-007-5
        poly.elasticity = self._config.elasticity  # AC-007-5
        self._space.add(body, poly)

        piece_id = self._next_id
        self._next_id += 1
        self._bodies[piece_id] = body
        return piece_id

    def step(self, dt: float) -> None:
        """dt 秒進める。内部では config.step_dt 刻みで繰り返す（D-11）。

        まだ進めていない時間に dt を足し、step_dt 以上ある分だけ step_dt ずつ進めて、
        残り（端数）は次の呼び出しに持ち越す。浮動小数点の誤差で回数が1回少なく
        ならないよう、比較には許容誤差 STEP_EPS を入れる。
        """
        step_dt = self._config.step_dt
        self._pending_time += dt
        while self._pending_time >= step_dt - STEP_EPS:
            self._space.step(step_dt)
            self._pending_time -= step_dt
        # 許容誤差の分だけ早めに進めたときに残るごく小さな負の値は 0 にする
        if self._pending_time < 0.0:
            self._pending_time = 0.0

    def poses(self) -> dict[int, Pose]:
        """全オブジェクトの位置・角度を ID ごとに返す（DES-009）。"""
        return {
            piece_id: Pose(
                x=float(body.position.x),
                y=float(body.position.y),
                angle_deg=math.degrees(body.angle),
            )
            for piece_id, body in self._bodies.items()
        }
