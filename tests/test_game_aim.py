"""M4 game の落下前の操作 AimController（DES-012）のテスト。

T-051: 初期位置・ドラッグ・移動の範囲。
T-053: キーによる移動。
T-055: ホイールとキーによる回転。
T-057: 制限時間と落下操作。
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



class TestTimeLimitAndDrop(AimTestCase):
    """T-057: 制限時間と落下操作。計時は update が初めて呼ばれたときから数える（DES-012）。

    経過時間は2進数で誤差なく表せる値（0.5・0.25 など）で進め、浮動小数点の誤差で境界がずれないようにする。
    """

    def test_req_006_remaining_seconds_is_ceiled_from_time_limit(self):
        """REQ-006 AC-006-13: 最初の update(0) で30、update(0.1) の後も30（切り上げ）、計29.0秒で1。"""
        aim = self.make_aim()
        aim.update(0.0)
        self.assertEqual(aim.remaining_seconds(), config.TIME_LIMIT_SECONDS)
        self.assertEqual(aim.remaining_seconds(), 30)
        aim.update(0.1)
        self.assertEqual(aim.remaining_seconds(), 30)

        aim = self.make_aim()
        aim.update(0.0)
        aim.update(28.5)
        self.assertEqual(aim.remaining_seconds(), 2)
        aim.update(0.5)  # 計29.0秒
        self.assertEqual(aim.remaining_seconds(), 1)

    def test_req_006_time_warning_when_5_seconds_or_less(self):
        """REQ-006 AC-006-27: 残り5秒より多い間は time_warning() が False、5秒以下で True。"""
        aim = self.make_aim()
        aim.update(0.0)
        self.assertFalse(aim.time_warning())
        aim.update(24.5)  # 残り5.5秒（表示は6）
        self.assertFalse(aim.time_warning())
        aim.update(0.5)  # 残り5.0秒
        self.assertTrue(aim.time_warning())
        aim.update(0.25)  # 残り4.75秒（表示は5）
        self.assertTrue(aim.time_warning())

    def test_req_006_request_drop_makes_next_update_true(self):
        """REQ-006 AC-006-4: request_drop() の後の update が True を返す。"""
        aim = self.make_aim()
        self.assertFalse(aim.update(0.0))
        self.assertFalse(aim.update(0.5))
        aim.request_drop()
        self.assertTrue(aim.update(0.5))

    def test_req_006_update_returns_true_when_time_limit_passes(self):
        """REQ-006 AC-006-14: 落下操作なしで計30秒経過した update が True を返す。"""
        aim = self.make_aim()
        self.assertFalse(aim.update(0.0))
        self.assertFalse(aim.update(29.5))
        self.assertTrue(aim.update(0.5))  # 計30.0秒

    def test_req_006_operations_are_ignored_after_time_out(self):
        """REQ-006 AC-006-14: 時間切れの後は移動・回転（押し続けている回転キーを含む）で pose() が変わらない。"""
        aim = self.make_aim()
        aim.update(0.0)
        self.assertTrue(aim.drag_start(CENTER_X, DROP_Y))
        aim.rotate_key(+1, True, False)
        aim.update(29.5)
        self.assertTrue(aim.update(0.5))  # 時間切れ（ドラッグ中・回転キーを押したまま）
        timed_out = aim.pose()

        aim.drag_move(CENTER_X + 100, DROP_Y)
        aim.drag_end()
        aim.update(1.0)  # 押し続けている回転キー
        aim.rotate_key(+1, False, False)
        aim.key_move(+1, False)
        aim.key_move(-1, True)
        aim.wheel(120)
        aim.rotate_key(-1, True, False)
        aim.update(1.0)
        aim.drag_start(timed_out.x, DROP_Y)
        aim.drag_move(timed_out.x - 100, DROP_Y)
        self.assertPose(aim.pose(), timed_out.x, timed_out.y, timed_out.angle_deg)

    def test_req_006_drop_stops_timer_and_no_auto_drop_after(self):
        """REQ-006 AC-006-15: 落下操作の後は計時が止まり、時間が経っても2回目の True（自動落下）が起きない。"""
        aim = self.make_aim()
        aim.update(0.0)
        aim.update(10.0)
        aim.request_drop()
        self.assertTrue(aim.update(0.5))
        remaining = aim.remaining_seconds()
        for _ in range(10):
            self.assertFalse(aim.update(5.0))  # 計60秒以上経過しても自動落下しない
        self.assertEqual(aim.remaining_seconds(), remaining)

    def test_req_006_request_drop_while_dragging_drops_and_ends_drag(self):
        """REQ-006 AC-006-22: ドラッグ中の request_drop() で落下し、ドラッグが終わる。"""
        aim = self.make_aim()
        aim.update(0.0)
        self.assertTrue(aim.drag_start(CENTER_X, DROP_Y))
        aim.drag_move(CENTER_X + 30, DROP_Y)
        aim.request_drop()
        aim.drag_move(CENTER_X + 200, DROP_Y)  # ドラッグは終わっているので動かない
        self.assertPose(aim.pose(), CENTER_X + 30)
        self.assertTrue(aim.update(0.1))
        self.assertPose(aim.pose(), CENTER_X + 30)


if __name__ == "__main__":
    unittest.main()
