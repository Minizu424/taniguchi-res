"""落下前の位置・角度の操作（DES-012）。

T-052 で初期位置・ドラッグ・移動の範囲を、T-054 でキーによる移動を、T-056 で回転を、
T-058 で制限時間と落下操作を実装した。

座標はすべてゲーム画面座標（1280×720、y は下向き）。角度は度で、右回り（時計回り）が正。
対応REQ: REQ-006（AC-006-1, AC-006-2, AC-006-5〜AC-006-8, AC-006-11, AC-006-12, AC-006-17〜AC-006-22,
AC-006-25〜AC-006-27, AC-006-4, AC-006-13〜AC-006-15）、design.md 9章 D-08
"""

import math

import numpy as np

from src.physics.world import Pose
from src.shape.piece_shape import PieceShape

INITIAL_X = 640.0  # 初期位置の重心 x（画面中央。D-08）
INITIAL_ANGLE_DEG = 0.0  # 初期角度（D-08）
DIRECTIONS = (-1, 1)  # 左（左回り）/ 右（右回り）


def _point_in_polygon(x: float, y: float, polygon: np.ndarray) -> bool:
    """点 (x, y) が多角形の内側にあるか（交差数による判定）。凹形状にも使える。"""
    inside = False
    count = len(polygon)
    for i in range(count):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % count]
        if (y1 > y) != (y2 > y):
            cross_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < cross_x:
                inside = not inside
    return inside


class AimController:
    """落下前のオブジェクトの位置・角度を操作する。

    - 作成直後は重心 x = 640・角度 0 で、y は drop_y に固定する（D-08, AC-006-7）。
    - ドラッグは輪郭の内側で始めた場合だけ受け付け、x の変化量だけ左右に動かす（AC-006-1, AC-006-17）。
    - 位置は、回転後の全頂点が x = 0〜SCREEN_W に収まるよう常に制限する（AC-006-8）。
    - クリック（drag_start・drag_end）では落下しない（AC-006-19）。
    - 移動キーは1回（キーリピートも1回）ごとに KEY_MOVE_PX だけ動かす。ドラッグ中は無視する
      （AC-006-5, AC-006-20, AC-006-22）。
    - 回転は重心を中心に行い、回転後も画面内に収まるよう位置を制限する（AC-006-2, D-08）。
      ホイールは回転量 ÷ WHEEL_UNIT × WHEEL_DEG_PER_NOTCH だけ回す（AC-006-11, AC-006-25, AC-006-26）。
      回転キーは押している間 update(dt) の経過時間 × ROTATE_SPEED_DEG だけ回し、リピートは無視する
      （AC-006-12, AC-006-21）。ドラッグ中も回転できる（AC-006-22）。
    - 制限時間は update が初めて呼ばれたときから数える（AC-006-13）。落下操作（request_drop）
      または時間切れの後の update で一度だけ True を返し、それ以降はすべての操作を無視する
      （AC-006-4, AC-006-14, AC-006-15）。
    """

    def __init__(self, shape: PieceShape, drop_y: float, config) -> None:
        self._vertices = np.asarray(shape.vertices, dtype=np.float64)
        self._drop_y = float(drop_y)
        self._screen_w = float(config.SCREEN_W)
        self._key_move_px = float(config.KEY_MOVE_PX)
        self._rotate_speed_deg = float(config.ROTATE_SPEED_DEG)
        self._wheel_deg_per_notch = float(config.WHEEL_DEG_PER_NOTCH)
        self._wheel_unit = float(config.WHEEL_UNIT)
        self._time_limit = float(config.TIME_LIMIT_SECONDS)
        self._warning_seconds = float(config.WARNING_SECONDS)
        self._elapsed: float | None = None  # 計時の開始前は None（最初の update で 0 から数える）
        self._drop_requested = False
        self._finished = False  # update が True を返した（落下した）後は True
        self._x = INITIAL_X
        self._angle_deg = INITIAL_ANGLE_DEG
        self._dragging = False
        self._last_drag_x = 0.0
        self._rotate_pressed = {direction: False for direction in DIRECTIONS}
        self._clamp_x()

    # --- 位置と形状 ---

    def pose(self) -> Pose:
        """現在の位置・角度（ゲーム画面座標）。"""
        return Pose(self._x, self._drop_y, self._angle_deg)

    def _outline(self) -> np.ndarray:
        """回転・平行移動した後の頂点列（ゲーム画面座標）。"""
        theta = math.radians(self._angle_deg)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        # y が下向きの座標系で、正の角度が画面上の右回りになる回転
        rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
        return self._vertices @ rotation.T + np.array([self._x, self._drop_y])

    def _clamp_x(self) -> None:
        """オブジェクト全体が画面の左端〜右端に収まるよう x を制限する（AC-006-8）。"""
        outline_x = self._outline()[:, 0]
        left = outline_x.min()
        right = outline_x.max()
        if left < 0.0:
            self._x -= left
        elif right > self._screen_w:
            self._x -= right - self._screen_w

    # --- ドラッグ ---

    def _accepting(self) -> bool:
        """操作を受け付けるか。落下操作・時間切れの後は受け付けない（AC-006-14）。"""
        return not (self._finished or self._drop_requested)

    def drag_start(self, x: float, y: float) -> bool:
        """輪郭の内側ならドラッグを始めて True を返す。外側なら False（AC-006-17）。"""
        if not self._accepting():
            return False
        self._dragging = _point_in_polygon(x, y, self._outline())
        if self._dragging:
            self._last_drag_x = x
        return self._dragging

    def drag_move(self, x: float, y: float) -> None:
        """前回からの x の変化量だけ左右に動かす。y は使わない（AC-006-1, AC-006-7）。"""
        if not self._dragging or not self._accepting():
            return
        self._x += x - self._last_drag_x
        self._last_drag_x = x
        self._clamp_x()

    def drag_end(self) -> None:
        """ドラッグを終え、その時点の位置で止める（AC-006-17）。"""
        self._dragging = False

    # --- キー ---

    def key_move(self, direction: int, is_repeat: bool) -> None:
        """移動キー1回分（KEY_MOVE_PX）だけ左右に動かす。

        direction は −1（左）/ +1（右）。キーリピートも1回分として動かす（AC-006-20）。
        ドラッグ中は位置を変えない（AC-006-22）。移動後の位置は画面内に制限する（AC-006-8）。

        Raises:
            ValueError: direction が −1・+1 以外のとき。
        """
        if direction not in DIRECTIONS or isinstance(direction, bool):
            raise ValueError(f"direction は -1 または 1: {direction!r}")
        if self._dragging or not self._accepting():
            return
        self._x += direction * self._key_move_px
        self._clamp_x()

    # --- 回転 ---

    def _rotate(self, delta_deg: float) -> None:
        """重心を中心に delta_deg だけ回し、画面からはみ出す場合は端に接する位置へ戻す（AC-006-2, D-08）。"""
        self._angle_deg += delta_deg
        self._clamp_x()

    def rotate_key(self, direction: int, pressed: bool, is_repeat: bool) -> None:
        """回転キーの押下・解放を受け取る。実際の回転は update(dt) で進める（AC-006-12）。

        direction は −1（左回り）/ +1（右回り）。キーリピートは無視する（AC-006-21）。
        ドラッグ中も受け付ける（AC-006-22）。

        Raises:
            ValueError: direction が −1・+1 以外のとき。
        """
        if direction not in DIRECTIONS or isinstance(direction, bool):
            raise ValueError(f"direction は -1 または 1: {direction!r}")
        if is_repeat or not self._accepting():
            return
        self._rotate_pressed[direction] = bool(pressed)

    def wheel(self, angle_delta_y: int) -> None:
        """ホイールの回転量（Qt の angleDelta().y()）に比例して回す。正で右回り。

        回転量 ÷ WHEEL_UNIT × WHEEL_DEG_PER_NOTCH だけ回し、イベントの回数は使わない
        （AC-006-11, AC-006-25, AC-006-26）。ドラッグ中も受け付ける（AC-006-22）。
        """
        if not self._accepting():
            return
        self._rotate(angle_delta_y / self._wheel_unit * self._wheel_deg_per_notch)

    # --- 落下と時間 ---

    def request_drop(self) -> None:
        """落下操作。次の update が True を返す。ドラッグ中ならドラッグを終える（AC-006-4, AC-006-22）。

        落下操作の時点で計時を止める（AC-006-15）。時間切れの後は無視する。
        """
        if not self._accepting():
            return
        self._drop_requested = True
        self._dragging = False

    def update(self, dt: float) -> bool:
        """時間を進め、落下すべきとき（落下操作または時間切れ）に一度だけ True を返す。

        - 最初の呼び出しで計時を始める（AC-006-13）。
        - 押している回転キーの分だけ dt × ROTATE_SPEED_DEG 回す（AC-006-12）。左右両方を
          押している場合は打ち消し合う。時間切れになる呼び出しでは、制限時間までの分だけ回す
          （AC-006-14）。
        - 落下操作または時間切れで True を返した後は、計時を止め、常に False を返す（AC-006-15）。
          クリックだけでは True を返さない（AC-006-19）。
        """
        if self._finished:
            return False
        if self._elapsed is None:
            self._elapsed = 0.0
        if self._drop_requested:
            self._finish()
            return True

        rotate_seconds = min(dt, self._time_limit - self._elapsed)
        rotate_direction = sum(d for d in DIRECTIONS if self._rotate_pressed[d])
        if rotate_direction != 0 and rotate_seconds > 0.0:
            self._rotate(rotate_direction * self._rotate_speed_deg * rotate_seconds)

        self._elapsed += dt
        if self._elapsed >= self._time_limit:
            self._elapsed = self._time_limit
            self._finish()
            return True
        return False

    def _finish(self) -> None:
        """落下した状態にし、以降の操作と計時を止める。"""
        self._finished = True
        self._dragging = False
        self._rotate_pressed = {direction: False for direction in DIRECTIONS}

    def _remaining(self) -> float:
        """残り時間（秒、小数）。計時の開始前は制限時間そのもの。"""
        if self._elapsed is None:
            return self._time_limit
        return max(0.0, self._time_limit - self._elapsed)

    def remaining_seconds(self) -> int:
        """残り時間を整数の秒（小数点以下を切り上げ）で返す（AC-006-13）。"""
        return math.ceil(self._remaining())

    def time_warning(self) -> bool:
        """残り時間が WARNING_SECONDS 以下なら True（AC-006-27）。"""
        return self._remaining() <= self._warning_seconds
