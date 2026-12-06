"""M4 game の落下前の操作 AimController（DES-012）のテスト。

T-051: 初期位置・ドラッグ・移動の範囲。
T-053: キーによる移動。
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


class TestKeyMove(AimTestCase):
    """T-053: キーによる移動。"""

    def test_req_006_key_move_moves_by_key_move_px(self):
        """REQ-006 AC-006-5, AC-006-18: key_move(+1) で x が KEY_MOVE_PX 増え、key_move(-1) で減る。"""
        aim = self.make_aim()
        aim.key_move(+1, False)
        self.assertPose(aim.pose(), CENTER_X + config.KEY_MOVE_PX)
        aim.key_move(-1, False)
        aim.key_move(-1, False)
        self.assertPose(aim.pose(), CENTER_X - config.KEY_MOVE_PX)

    def test_req_006_key_repeat_moves_once_per_event(self):
        """REQ-006 AC-006-20: is_repeat=True（キーリピート）でも1回分ずつ動く。"""
        aim = self.make_aim()
        aim.key_move(+1, False)
        aim.key_move(+1, True)
        aim.key_move(+1, True)
        self.assertPose(aim.pose(), CENTER_X + 3 * config.KEY_MOVE_PX)

    def test_req_006_key_move_starts_from_position_after_drag(self):
        """REQ-006 AC-006-6: ドラッグで動かした後のキー移動は、移動後の位置を起点にする。"""
        aim = self.make_aim()
        self.assertTrue(aim.drag_start(CENTER_X, DROP_Y))
        aim.drag_move(CENTER_X + 50, DROP_Y)
        aim.drag_end()
        aim.key_move(+1, False)
        self.assertPose(aim.pose(), CENTER_X + 50 + config.KEY_MOVE_PX)

    def test_req_006_drag_starts_from_position_after_key_move(self):
        """REQ-006 AC-006-6: キーで動かした後のドラッグは、移動後の位置を起点にする。"""
        aim = self.make_aim()
        aim.key_move(+1, False)
        moved_x = CENTER_X + config.KEY_MOVE_PX
        self.assertTrue(aim.drag_start(moved_x, DROP_Y))
        aim.drag_move(moved_x + 50, DROP_Y)
        aim.drag_end()
        self.assertPose(aim.pose(), moved_x + 50)

    def test_req_006_key_move_is_ignored_while_dragging(self):
        """REQ-006 AC-006-22: ドラッグ中の key_move（キーリピートを含む）では動かない。"""
        aim = self.make_aim()
        self.assertTrue(aim.drag_start(CENTER_X, DROP_Y))
        aim.key_move(+1, False)
        aim.key_move(+1, True)
        aim.key_move(-1, False)
        self.assertPose(aim.pose(), CENTER_X)
        # ドラッグ中もカーソルの動きには追従する
        aim.drag_move(CENTER_X + 30, DROP_Y)
        self.assertPose(aim.pose(), CENTER_X + 30)
        # ドラッグを終えればキー移動が効く
        aim.drag_end()
        aim.key_move(+1, False)
        self.assertPose(aim.pose(), CENTER_X + 30 + config.KEY_MOVE_PX)

    def test_req_006_key_move_stops_at_screen_edges(self):
        """REQ-006 AC-006-8: 端でのキー移動は、オブジェクトの端が x = 1280・0 に接する位置で止まる。"""
        aim = self.make_aim()
        presses = int(config.SCREEN_W / config.KEY_MOVE_PX) + 10
        for _ in range(presses):
            aim.key_move(+1, True)
        self.assertPose(aim.pose(), config.SCREEN_W - HALF)
        for _ in range(presses * 2):
            aim.key_move(-1, True)
        self.assertPose(aim.pose(), HALF)

    def test_req_006_key_move_rejects_invalid_direction(self):
        """REQ-006（DES-012 例外）: direction が −1・+1 以外（0・2）なら ValueError。"""
        aim = self.make_aim()
        for direction in (0, 2):
            for is_repeat in (False, True):
                with self.subTest(direction=direction, is_repeat=is_repeat):
                    with self.assertRaises(ValueError):
                        aim.key_move(direction, is_repeat)
        self.assertPose(aim.pose(), CENTER_X)


if __name__ == "__main__":
    unittest.main()
