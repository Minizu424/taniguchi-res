"""M3 physics のテスト（design.md 3.2・3.3、DES-009）。

- T-030: データ型 Pose・PhysicsConfig
- T-032: 重力・土台・床・オブジェクトの追加（PhysicsWorld）
"""

import importlib
import unittest

import numpy as np

from src.shape.piece_shape import PieceShape


def load_world():
    """src.physics.world を読み込む。未実装のときは各テストが個別に失敗する。"""
    return importlib.import_module("src.physics.world")


# ---- T-032 のテスト用の補助 ----

SQUARE_SIDE = 50.0  # テスト用の正方形の一辺（px）
HALF = SQUARE_SIDE / 2
SETTLE_SECONDS = 3.0  # 落下・着地して止まるまで進める時間（秒）
REST_TOL_PX = 1.0  # 静止位置の許容誤差（px）
STILL_TOL_PX = 0.5  # 「止まっている」とみなす、追加の 0.5 秒間の移動量の上限（px）


def make_polygon_shape(vertices):
    """頂点列から PieceShape を作る（重心を原点とした頂点列をそのまま使う）。"""
    vertices = np.asarray(vertices, dtype=np.float64)
    size = int(SQUARE_SIDE)
    return PieceShape(
        vertices=vertices,
        area=SQUARE_SIDE * SQUARE_SIDE,
        length=float(np.hypot(SQUARE_SIDE, SQUARE_SIDE)),
        scale=1.0,
        cutout=np.zeros((size, size, 4), dtype=np.uint8),
        centroid_in_cutout=(HALF, HALF),
    )


def make_square_shape():
    """一辺 50px・重心が原点の正方形の PieceShape（ワールド座標は y 下向き）。"""
    return make_polygon_shape(
        [[-HALF, -HALF], [HALF, -HALF], [HALF, HALF], [-HALF, HALF]]
    )


class TestPose(unittest.TestCase):
    def test_req_007_pose_can_be_created_with_x_y_angle_deg(self):
        """REQ-007: Pose を (x, y, angle_deg) の順で作れる。"""
        world = load_world()
        pose = world.Pose(640.0, 500.0, 15.0)
        self.assertEqual(pose.x, 640.0)
        self.assertEqual(pose.y, 500.0)
        self.assertEqual(pose.angle_deg, 15.0)

    def test_req_007_pose_can_be_created_with_keywords(self):
        """REQ-007: Pose を x, y, angle_deg のキーワード引数で作れる。"""
        world = load_world()
        pose = world.Pose(x=100.0, y=200.0, angle_deg=-30.0)
        self.assertEqual(pose.x, 100.0)
        self.assertEqual(pose.y, 200.0)
        self.assertEqual(pose.angle_deg, -30.0)


class TestPhysicsConfigDefaults(unittest.TestCase):
    def setUp(self):
        self.config = load_world().PhysicsConfig()

    def test_req_007_default_gravity_is_900(self):
        """REQ-007 AC-007-1: 重力加速度の既定値は 900.0 px/秒²。"""
        self.assertAlmostEqual(self.config.gravity, 900.0)

    def test_req_007_default_density_is_1_0(self):
        """REQ-007 AC-007-4: 密度の既定値は 1.0。"""
        self.assertAlmostEqual(self.config.density, 1.0)

    def test_req_007_default_friction_is_0_7(self):
        """REQ-007 AC-007-5: 摩擦係数の既定値は 0.7。"""
        self.assertAlmostEqual(self.config.friction, 0.7)

    def test_req_007_default_elasticity_is_0_1(self):
        """REQ-007 AC-007-5: 反発係数の既定値は 0.1。"""
        self.assertAlmostEqual(self.config.elasticity, 0.1)

    def test_req_008_default_settle_speed_is_2_0(self):
        """REQ-008 AC-008-2: 静止とみなす並進速度の既定値は 2.0 px/秒。"""
        self.assertAlmostEqual(self.config.settle_speed, 2.0)

    def test_req_008_default_settle_angular_speed_deg_is_1_0(self):
        """REQ-008 AC-008-2: 静止とみなす角速度の既定値は 1.0 度/秒。"""
        self.assertAlmostEqual(self.config.settle_angular_speed_deg, 1.0)

    def test_req_008_default_settle_duration_is_2_0(self):
        """REQ-008 AC-008-2: 静止の継続時間の既定値は 2.0 秒。"""
        self.assertAlmostEqual(self.config.settle_duration, 2.0)

    def test_req_008_default_floor_y_is_700(self):
        """REQ-008 AC-008-5: 床の上面の既定値は y = 700.0。"""
        self.assertAlmostEqual(self.config.floor_y, 700.0)

    def test_req_008_default_base_rect_is_390_550_500_150(self):
        """REQ-008 AC-008-11: 土台の既定値は (x, 上面 y, 幅, 高さ) = (390, 550, 500, 150)。"""
        self.assertEqual(tuple(self.config.base_rect), (390.0, 550.0, 500.0, 150.0))

    def test_req_007_default_step_dt_is_1_over_120(self):
        """REQ-007（NFR-002）: 物理演算の固定時間刻みの既定値は 1/120 秒。"""
        self.assertAlmostEqual(self.config.step_dt, 1 / 120)


class TestPhysicsWorldBasic(unittest.TestCase):
    """T-032: PhysicsWorld の重力・土台・床・オブジェクトの追加（DES-009）。"""

    def setUp(self):
        self.world_mod = load_world()
        self.config = self.world_mod.PhysicsConfig()
        self.world = self.world_mod.PhysicsWorld(self.config)

    def drop_square(self, x, y):
        """正方形を重心 (x, y)・角度 0 で add_piece し、ID を返す。"""
        return self.world.add_piece(make_square_shape(), self.world_mod.Pose(x, y, 0.0))

    def assert_rests_at(self, piece_id, x, rest_y):
        """SETTLE_SECONDS 進めた後、重心が (x, rest_y) 付近で止まっていることを確認する。"""
        self.world.step(SETTLE_SECONDS)
        pose = self.world.poses()[piece_id]
        self.assertAlmostEqual(pose.y, rest_y, delta=REST_TOL_PX)
        self.assertAlmostEqual(pose.x, x, delta=REST_TOL_PX)
        # さらに 0.5 秒進めても位置がほとんど変わらない（止まっている）
        self.world.step(0.5)
        later = self.world.poses()[piece_id]
        self.assertLessEqual(abs(later.x - pose.x), STILL_TOL_PX)
        self.assertLessEqual(abs(later.y - pose.y), STILL_TOL_PX)

    # (1) AC-007-1
    def test_req_007_free_fall_distance_is_half_g_t_squared(self):
        """REQ-007 AC-007-1: 空中の正方形を t 秒進めると落下距離が ½×900×t²（衝突前、誤差5%以内）。"""
        t = 0.5
        start_y = 100.0  # 下端 125。0.5 秒で約 112.5px 落ちても土台（上面 550）に届かない
        piece_id = self.drop_square(640.0, start_y)
        self.world.step(t)
        fallen = self.world.poses()[piece_id].y - start_y
        expected = 0.5 * 900.0 * t * t
        self.assertAlmostEqual(fallen, expected, delta=expected * 0.05)

    # (2) AC-008-11
    def test_req_008_square_dropped_on_base_rests_on_base_top(self):
        """REQ-008 AC-008-11: 土台（x 390〜890、上面 y 550）の上に落とした正方形が土台の上面で止まる。"""
        piece_id = self.drop_square(640.0, 400.0)
        self.assert_rests_at(piece_id, 640.0, 550.0 - HALF)

    # (3) AC-008-5, D-07
    def test_req_008_square_dropped_left_of_base_falls_to_floor(self):
        """REQ-008 AC-008-5: 土台の左の外（x = 100）に落とした正方形が床（y 700）まで落ちて止まる。"""
        piece_id = self.drop_square(100.0, 400.0)
        self.assert_rests_at(piece_id, 100.0, 700.0 - HALF)

    def test_req_008_square_dropped_right_of_base_falls_to_floor(self):
        """REQ-008 AC-008-5: 土台の右の外（x = 1200）に落とした正方形が床（y 700）まで落ちて止まる。"""
        piece_id = self.drop_square(1200.0, 400.0)
        self.assert_rests_at(piece_id, 1200.0, 700.0 - HALF)

    def test_req_008_square_dropped_off_screen_falls_to_floor(self):
        """REQ-008 AC-008-5, D-07: 画面外（x = −200）に落とした正方形も床（y 700）まで落ちて止まる。"""
        piece_id = self.drop_square(-200.0, 400.0)
        self.assert_rests_at(piece_id, -200.0, 700.0 - HALF)

    # (4) AC-006-3
    def test_req_006_nothing_moves_before_add_piece(self):
        """REQ-006 AC-006-3: add_piece する前は世界にオブジェクトがなく、step しても何も現れない。"""
        self.assertEqual(self.world.poses(), {})
        self.world.step(1.0)
        self.assertEqual(self.world.poses(), {})

    # (5) DES-009 例外
    def test_req_007_add_piece_with_two_vertices_raises_value_error(self):
        """REQ-007（DES-009）: 頂点数2の形状を add_piece すると ValueError。"""
        shape = make_polygon_shape([[-HALF, 0.0], [HALF, 0.0]])
        with self.assertRaises(ValueError):
            self.world.add_piece(shape, self.world_mod.Pose(640.0, 100.0, 0.0))

    # (6) D-11
    def test_req_007_step_1_30_equals_four_steps_of_1_120(self):
        """REQ-007（NFR-002, D-11）: step(1/30) と step(1/120)×4 の結果が一致する。"""
        world_mod = self.world_mod
        world_a = world_mod.PhysicsWorld(world_mod.PhysicsConfig())
        world_b = world_mod.PhysicsWorld(world_mod.PhysicsConfig())
        id_a = world_a.add_piece(make_square_shape(), world_mod.Pose(640.0, 100.0, 0.0))
        id_b = world_b.add_piece(make_square_shape(), world_mod.Pose(640.0, 100.0, 0.0))
        for _ in range(10):  # 1/30 秒 × 10 回 = 1/3 秒分を比べる
            world_a.step(1 / 30)
            for _ in range(4):
                world_b.step(1 / 120)
            pose_a = world_a.poses()[id_a]
            pose_b = world_b.poses()[id_b]
            self.assertAlmostEqual(pose_a.x, pose_b.x, places=9)
            self.assertAlmostEqual(pose_a.y, pose_b.y, places=9)
            self.assertAlmostEqual(pose_a.angle_deg, pose_b.angle_deg, places=9)


if __name__ == "__main__":
    unittest.main()
