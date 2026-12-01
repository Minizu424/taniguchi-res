"""M3 physics のデータ型 Pose・PhysicsConfig（design.md 3.3、DES-009）のテスト。T-030。"""

import importlib
import unittest


def load_world():
    """src.physics.world を読み込む。未実装のときは各テストが個別に失敗する。"""
    return importlib.import_module("src.physics.world")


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


if __name__ == "__main__":
    unittest.main()
