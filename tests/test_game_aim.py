"""M4 game の落下前の操作 AimController（DES-012）のテスト。

T-051: 初期位置・ドラッグ・移動の範囲。
座標はすべてゲーム画面座標（1280×720、y は下向き）。
"""

import importlib
import unittest

import numpy as np

from src.game import config
from src.shape.piece_shape import PieceShape

SQUARE_SIZE = 100.0
HALF = SQUARE_SIZE / 2
DROP_Y = float(config.DROP_CENTROID_SCREEN_Y)  # 80
CENTER_X = 640.0


def load_aim_controller():
    """src.game.aim.AimController を読み込む。未実装のときは各テストが個別に失敗する。"""
    return importlib.import_module("src.game.aim").AimController


def make_square_shape(size: float = SQUARE_SIZE) -> PieceShape:
    """重心を原点とした一辺 size px の正方形。"""
    half = size / 2
    vertices = np.array([[-half, -half], [half, -half], [half, half], [-half, half]], dtype=np.float64)
    cutout = np.zeros((int(size), int(size), 4), dtype=np.uint8)
    return PieceShape(vertices=vertices, area=size * size, length=float(np.hypot(size, size)),
                      scale=1.0, cutout=cutout, centroid_in_cutout=(half, half))


class AimTestCase(unittest.TestCase):
    def make_aim(self):
        AimController = load_aim_controller()
        return AimController(make_square_shape(), DROP_Y, config)

    def assertPose(self, pose, x, y=DROP_Y, angle_deg=0.0):
        self.assertAlmostEqual(pose.x, x, delta=1e-6)
        self.assertAlmostEqual(pose.y, y, delta=1e-6)
        self.assertAlmostEqual(pose.angle_deg, angle_deg, delta=1e-6)


class TestInitialPose(AimTestCase):
    def test_req_006_initial_pose_is_center_angle_0_at_drop_y(self):
        """REQ-006 AC-006-7（D-08）: 作成直後の pose() は x = 640、角度 0、y = drop_y。"""
        aim = self.make_aim()
        self.assertPose(aim.pose(), CENTER_X)


class TestDragStart(AimTestCase):
    def test_req_006_drag_start_inside_is_true_outside_is_false(self):
        """REQ-006 AC-006-17: 輪郭の内側の drag_start は True、外側は False。"""
        inside = [(CENTER_X, DROP_Y), (CENTER_X + 40, DROP_Y - 40), (CENTER_X - 45, DROP_Y + 45)]
        outside = [(CENTER_X + 60, DROP_Y), (CENTER_X, DROP_Y + 60),
                   (CENTER_X - 60, DROP_Y - 60), (100.0, 600.0)]
        for x, y in inside:
            with self.subTest(point=(x, y), expected=True):
                aim = self.make_aim()
                self.assertTrue(aim.drag_start(x, y))
        for x, y in outside:
            with self.subTest(point=(x, y), expected=False):
                aim = self.make_aim()
                self.assertFalse(aim.drag_start(x, y))

    def test_req_006_drag_start_follows_moved_piece(self):
        """REQ-006 AC-006-17: 移動した後は、移動後の位置で内側・外側を判定する。"""
        aim = self.make_aim()
        self.assertTrue(aim.drag_start(CENTER_X, DROP_Y))
        aim.drag_move(CENTER_X + 200, DROP_Y)
        aim.drag_end()
        self.assertFalse(aim.drag_start(CENTER_X, DROP_Y))
        self.assertTrue(aim.drag_start(CENTER_X + 200, DROP_Y))


class TestDragMove(AimTestCase):
    def test_req_006_drag_moves_only_horizontally(self):
        """REQ-006 AC-006-1, AC-006-7: ドラッグで x が +50、y が +80 動くと、x だけ +50 動き y は drop_y のまま。"""
        aim = self.make_aim()
        self.assertTrue(aim.drag_start(CENTER_X, DROP_Y))
        aim.drag_move(CENTER_X + 50, DROP_Y + 80)
        self.assertPose(aim.pose(), CENTER_X + 50)

    def test_req_006_drag_follows_cursor_in_steps(self):
        """REQ-006 AC-006-1: 前回からの x の変化量だけ動く（複数回の drag_move の合計）。"""
        aim = self.make_aim()
        self.assertTrue(aim.drag_start(CENTER_X + 10, DROP_Y))
        aim.drag_move(CENTER_X + 40, DROP_Y)
        aim.drag_move(CENTER_X - 20, DROP_Y + 30)
        self.assertPose(aim.pose(), CENTER_X - 30)

    def test_req_006_drag_from_outside_does_not_move(self):
        """REQ-006 AC-006-17: 外側から始めたドラッグでは動かない。"""
        aim = self.make_aim()
        self.assertFalse(aim.drag_start(CENTER_X + 100, DROP_Y))
        aim.drag_move(CENTER_X + 300, DROP_Y)
        self.assertPose(aim.pose(), CENTER_X)

    def test_req_006_drag_move_without_drag_start_does_not_move(self):
        """REQ-006 AC-006-17: drag_start なしの drag_move（ボタンを押していないカーソル移動）では動かない。"""
        aim = self.make_aim()
        aim.drag_move(CENTER_X + 300, DROP_Y)
        aim.drag_move(CENTER_X - 300, DROP_Y)
        self.assertPose(aim.pose(), CENTER_X)

    def test_req_006_drag_move_after_drag_end_does_not_move(self):
        """REQ-006 AC-006-17: drag_end の後の drag_move では動かず、その時点の位置で止まる。"""
        aim = self.make_aim()
        self.assertTrue(aim.drag_start(CENTER_X, DROP_Y))
        aim.drag_move(CENTER_X + 50, DROP_Y)
        aim.drag_end()
        aim.drag_move(CENTER_X + 300, DROP_Y)
        self.assertPose(aim.pose(), CENTER_X + 50)


class TestMoveLimit(AimTestCase):
    def test_req_006_drag_beyond_right_edge_stops_at_edge(self):
        """REQ-006 AC-006-8: 右端を超える位置へのドラッグで、オブジェクトの右端が x = 1280 に接する位置で止まる。"""
        aim = self.make_aim()
        self.assertTrue(aim.drag_start(CENTER_X, DROP_Y))
        aim.drag_move(CENTER_X + 1000, DROP_Y)
        self.assertPose(aim.pose(), config.SCREEN_W - HALF)

    def test_req_006_drag_beyond_left_edge_stops_at_edge(self):
        """REQ-006 AC-006-8: 左端を超える位置へのドラッグで、オブジェクトの左端が x = 0 に接する位置で止まる。"""
        aim = self.make_aim()
        self.assertTrue(aim.drag_start(CENTER_X, DROP_Y))
        aim.drag_move(CENTER_X - 1000, DROP_Y)
        self.assertPose(aim.pose(), HALF)


# 回転キーで1秒回したときの角度の許容誤差（度）。〈許容誤差〉は TBD-32 で未決のため、
# update(dt) の経過時間で回転させる実装なら誤差なく一致する前提で小さな値を置く。
ROTATE_TOLERANCE_DEG = 1e-6


def half_extent_x(angle_deg: float) -> float:
    """角度 angle_deg に回転した一辺 SQUARE_SIZE の正方形の、重心から左右の端までの距離。"""
    theta = np.radians(angle_deg)
    return HALF * (abs(np.cos(theta)) + abs(np.sin(theta)))


class TestRotation(AimTestCase):
    """T-055: ホイールとキーによる回転。角度は右回り（時計回り）が正。"""

    def test_req_006_wheel_notch_rotates_clockwise_and_counterclockwise(self):
        """REQ-006 AC-006-11, AC-006-26: wheel(120) で +WHEEL_DEG_PER_NOTCH（右回り）、wheel(-120) で −。"""
        aim = self.make_aim()
        aim.wheel(120)
        self.assertPose(aim.pose(), CENTER_X, angle_deg=config.WHEEL_DEG_PER_NOTCH)

        aim = self.make_aim()
        aim.wheel(-120)
        self.assertPose(aim.pose(), CENTER_X, angle_deg=-config.WHEEL_DEG_PER_NOTCH)

    def test_req_006_wheel_half_notch_rotates_half_angle(self):
        """REQ-006 AC-006-11: wheel(60) で1目盛りの半分の角度だけ回る。"""
        aim = self.make_aim()
        aim.wheel(60)
        self.assertPose(aim.pose(), CENTER_X, angle_deg=config.WHEEL_DEG_PER_NOTCH / 2)

    def test_req_006_wheel_angle_does_not_depend_on_event_count(self):
        """REQ-006 AC-006-25: wheel(60) を2回と wheel(120) を1回で同じ角度になる。"""
        twice = self.make_aim()
        twice.wheel(60)
        twice.wheel(60)
        once = self.make_aim()
        once.wheel(120)
        self.assertAlmostEqual(twice.pose().angle_deg, once.pose().angle_deg, delta=1e-9)

    def test_req_006_rotate_key_rotates_at_rotate_speed_while_pressed(self):
        """REQ-006 AC-006-12, AC-006-2: 回転キーを押して計1秒で ROTATE_SPEED_DEG、離した後は変わらない。"""
        for direction in (+1, -1):
            with self.subTest(direction=direction):
                aim = self.make_aim()
                aim.rotate_key(direction, True, False)
                aim.update(0.5)
                aim.update(0.5)
                expected = direction * config.ROTATE_SPEED_DEG
                self.assertAlmostEqual(aim.pose().angle_deg, expected, delta=ROTATE_TOLERANCE_DEG)
                aim.rotate_key(direction, False, False)
                aim.update(0.5)
                self.assertAlmostEqual(aim.pose().angle_deg, expected, delta=ROTATE_TOLERANCE_DEG)

    def test_req_006_rotate_key_repeat_does_not_add_rotation(self):
        """REQ-006 AC-006-21: is_repeat=True の回転キーで回転量が増えない。"""
        aim = self.make_aim()
        aim.rotate_key(+1, True, False)
        for _ in range(10):
            aim.rotate_key(+1, True, True)
        self.assertAlmostEqual(aim.pose().angle_deg, 0.0, delta=ROTATE_TOLERANCE_DEG)
        aim.update(1.0)
        for _ in range(10):
            aim.rotate_key(+1, True, True)
        self.assertAlmostEqual(aim.pose().angle_deg, config.ROTATE_SPEED_DEG, delta=ROTATE_TOLERANCE_DEG)

    def test_req_006_rotation_keeps_centroid(self):
        """REQ-006 AC-006-2: 回転の前後で重心の位置が変わらない（端で制限されない位置）。"""
        aim = self.make_aim()
        aim.wheel(120 * 3)
        self.assertAlmostEqual(aim.pose().x, CENTER_X, delta=1e-6)
        self.assertAlmostEqual(aim.pose().y, DROP_Y, delta=1e-6)
        aim.rotate_key(-1, True, False)
        aim.update(0.25)
        aim.rotate_key(-1, False, False)
        self.assertAlmostEqual(aim.pose().x, CENTER_X, delta=1e-6)
        self.assertAlmostEqual(aim.pose().y, DROP_Y, delta=1e-6)

    def test_req_006_rotation_near_edge_is_pushed_back_inside(self):
        """REQ-006 AC-006-8（D-08）: 端の近くで回転して画面からはみ出す場合、端に接する位置へ戻る。"""
        notches_for_45_deg = 45.0 / config.WHEEL_DEG_PER_NOTCH
        angle_delta = int(round(120 * notches_for_45_deg))
        for edge, drag_to, expected_x in (
            ("right", CENTER_X + 1000, lambda a: config.SCREEN_W - half_extent_x(a)),
            ("left", CENTER_X - 1000, lambda a: half_extent_x(a)),
        ):
            with self.subTest(edge=edge):
                aim = self.make_aim()
                self.assertTrue(aim.drag_start(CENTER_X, DROP_Y))
                aim.drag_move(drag_to, DROP_Y)
                aim.drag_end()
                aim.wheel(angle_delta)
                angle = aim.pose().angle_deg
                self.assertGreater(abs(angle), 1.0)  # 実際に回っている
                self.assertAlmostEqual(aim.pose().x, expected_x(angle), delta=1e-6)
                self.assertAlmostEqual(aim.pose().y, DROP_Y, delta=1e-6)

    def test_req_006_rotation_works_while_dragging(self):
        """REQ-006 AC-006-22: ドラッグ中もホイール・回転キーで回転できる。"""
        aim = self.make_aim()
        self.assertTrue(aim.drag_start(CENTER_X, DROP_Y))
        aim.wheel(120)
        self.assertAlmostEqual(aim.pose().angle_deg, config.WHEEL_DEG_PER_NOTCH, delta=1e-9)
        aim.rotate_key(+1, True, False)
        aim.update(0.5)
        aim.rotate_key(+1, False, False)
        expected = config.WHEEL_DEG_PER_NOTCH + config.ROTATE_SPEED_DEG * 0.5
        self.assertAlmostEqual(aim.pose().angle_deg, expected, delta=ROTATE_TOLERANCE_DEG)
        # ドラッグは続いている
        aim.drag_move(CENTER_X + 40, DROP_Y)
        self.assertAlmostEqual(aim.pose().x, CENTER_X + 40, delta=1e-6)


class TestClickDoesNotDrop(AimTestCase):
    def test_req_006_click_does_not_drop(self):
        """REQ-006 AC-006-19: drag_start・drag_end だけでは update が True を返さない（クリックで落下しない）。"""
        aim = self.make_aim()
        self.assertFalse(aim.update(0.0))
        self.assertTrue(aim.drag_start(CENTER_X, DROP_Y))
        aim.drag_end()
        for _ in range(5):
            self.assertFalse(aim.update(0.1))
        self.assertFalse(aim.drag_start(CENTER_X + 100, DROP_Y))
        aim.drag_end()
        self.assertFalse(aim.update(0.1))


if __name__ == "__main__":
    unittest.main()
