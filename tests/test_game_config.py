"""M4 game の定数 config（design.md 3.4）のテスト。T-047。"""

import importlib
import numbers
import unittest
from pathlib import PurePath


def load_config():
    """src.game.config を読み込む。未実装のときは各テストが個別に失敗する。"""
    return importlib.import_module("src.game.config")


class TestScreenConstants(unittest.TestCase):
    def test_nfr_004_screen_size_is_1280x720(self):
        """NFR-004-1: ゲーム画面の大きさは 1280×720。"""
        config = load_config()
        self.assertEqual(config.SCREEN_W, 1280)
        self.assertEqual(config.SCREEN_H, 720)


class TestAimAndScrollConstants(unittest.TestCase):
    def test_req_006_drop_centroid_screen_y_is_80(self):
        """REQ-006 AC-006-7: 落下前のオブジェクトの重心の画面 y は 80。"""
        config = load_config()
        self.assertEqual(config.DROP_CENTROID_SCREEN_Y, 80)

    def test_req_006_min_gap_is_150(self):
        """REQ-006 AC-006-9: タワーの最上部との最小の間隔は 150。"""
        config = load_config()
        self.assertEqual(config.MIN_GAP, 150)

    def test_req_006_scroll_seconds_is_0_5(self):
        """REQ-006 AC-006-24: スクロールにかける時間は 0.5 秒。"""
        config = load_config()
        self.assertAlmostEqual(config.SCROLL_SECONDS, 0.5)

    def test_req_006_time_limit_seconds_is_30(self):
        """REQ-006 AC-006-13: 落下前の操作の制限時間は 30 秒。"""
        config = load_config()
        self.assertEqual(config.TIME_LIMIT_SECONDS, 30)

    def test_req_006_warning_seconds_is_5(self):
        """REQ-006 AC-006-27: 残り時間の警告表示は 5 秒。"""
        config = load_config()
        self.assertEqual(config.WARNING_SECONDS, 5)

    def test_req_006_wheel_unit_is_120(self):
        """REQ-006 AC-006-11: ホイールの1ノッチの単位は 120。"""
        config = load_config()
        self.assertEqual(config.WHEEL_UNIT, 120)

    def test_req_006_tentative_operation_values_are_positive(self):
        """REQ-006 AC-006-5, AC-006-11, AC-006-12: 仮の値（TBD-30, TBD-32）は正の数。"""
        config = load_config()
        for name in ("KEY_MOVE_PX", "ROTATE_SPEED_DEG", "WHEEL_DEG_PER_NOTCH"):
            with self.subTest(name=name):
                value = getattr(config, name)
                self.assertIsInstance(value, numbers.Real)
                self.assertNotIsInstance(value, bool)
                self.assertGreater(value, 0)


class TestExtractionConstants(unittest.TestCase):
    def test_req_003_yolo_score_min_is_0_5(self):
        """REQ-003 AC-003-5: YOLO の信頼度の下限は 0.5。"""
        config = load_config()
        self.assertAlmostEqual(config.YOLO_SCORE_MIN, 0.5)

    def test_req_003_classic_min_area_ratio_is_0_01(self):
        """REQ-003 AC-003-6: 従来手法の候補の面積の下限は画像の 1%。"""
        config = load_config()
        self.assertAlmostEqual(config.CLASSIC_MIN_AREA_RATIO, 0.01)

    def test_req_003_model_path_points_to_yolov8n_seg_onnx(self):
        """REQ-003 備考: モデルのパスは models/yolov8n-seg.onnx。"""
        config = load_config()
        self.assertEqual(
            PurePath(config.MODEL_PATH).parts[-2:],
            ("models", "yolov8n-seg.onnx"),
        )

    def test_req_003_capture_long_side_is_1280(self):
        """REQ-003（design.md 9章 D-05）: 撮影画像の正規化後の長辺は 1280。"""
        config = load_config()
        self.assertEqual(config.CAPTURE_LONG_SIDE, 1280)


class TestFastSamConstants(unittest.TestCase):
    """T-116: FastSAM-s の定数（REQ-003 備考・AC-003-9 / design.md 3.4、CR-003）。"""

    def test_req_003_fastsam_model_path_points_to_fastsam_s_onnx(self):
        """REQ-003 備考: FastSAM のモデルのパスは models/FastSAM-s.onnx（TBD-40）。"""
        config = load_config()
        self.assertEqual(
            PurePath(config.FASTSAM_MODEL_PATH).parts[-2:],
            ("models", "FastSAM-s.onnx"),
        )

    def test_req_003_fastsam_model_path_is_next_to_yolo_model(self):
        """REQ-003 備考: FastSAM のモデルは YOLO のモデルと同じ models/ にある（同じ方法で絶対パスを作る）。"""
        config = load_config()
        self.assertEqual(PurePath(config.FASTSAM_MODEL_PATH).parent, PurePath(config.MODEL_PATH).parent)

    def test_req_003_ac_003_9_fastsam_params_is_a_fastsam_params(self):
        """REQ-003 AC-003-9: FASTSAM_PARAMS は M1 の FastSamParams（design.md 3.3）。"""
        from src.vision.extraction import FastSamParams

        config = load_config()
        self.assertIsInstance(config.FASTSAM_PARAMS, FastSamParams)

    def test_req_003_ac_003_9_fastsam_params_are_tbd_45_values(self):
        """REQ-003 AC-003-9: FASTSAM_PARAMS は TBD-45 の値（design.md 3.4）。"""
        config = load_config()
        p = config.FASTSAM_PARAMS
        self.assertAlmostEqual(p.conf, 0.4)
        self.assertAlmostEqual(p.nms_iou, 0.7)
        self.assertAlmostEqual(p.min_area_ratio, 0.005)
        self.assertAlmostEqual(p.max_area_ratio, 0.5)
        self.assertAlmostEqual(p.hand_inside_ratio, 0.6)
        self.assertAlmostEqual(p.contain_ratio, 0.8)
        self.assertAlmostEqual(p.edge_band, 0.15)
        self.assertEqual(p.max_candidates, 8)
        self.assertIsInstance(p.max_candidates, int)


class TestShapeConstants(unittest.TestCase):
    def test_req_005_max_vertices_is_300(self):
        """REQ-005 AC-005-11: ゲーム内形状の頂点数の上限は 300。"""
        config = load_config()
        self.assertEqual(config.MAX_VERTICES, 300)

    def test_req_005_ac_005_4_size_params_base_scale_is_0_15(self):
        """REQ-005 AC-005-4: 基準倍率は 0.15（TBD-27・CR-002 の暫定値。T-097）。"""
        config = load_config()
        self.assertAlmostEqual(config.SIZE_PARAMS.base_scale, 0.15)

    def test_req_005_ac_005_6_size_params_area_is_2500_to_20000(self):
        """REQ-005 AC-005-6: 面積の下限・上限は 2500px²・20000px²（TBD-27・CR-002 の暫定値。T-097）。"""
        config = load_config()
        self.assertAlmostEqual(config.SIZE_PARAMS.area_min, 2500.0)
        self.assertAlmostEqual(config.SIZE_PARAMS.area_max, 20000.0)

    def test_req_005_ac_005_7_size_params_length_is_50_to_180(self):
        """REQ-005 AC-005-7: 長さの下限・上限は 50px・180px（TBD-27・CR-002 の暫定値。T-097）。"""
        config = load_config()
        self.assertAlmostEqual(config.SIZE_PARAMS.length_min, 50.0)
        self.assertAlmostEqual(config.SIZE_PARAMS.length_max, 180.0)

    def test_req_005_ac_005_11_size_params_max_vertices_is_300(self):
        """REQ-005 AC-005-11: SIZE_PARAMS の頂点数の上限は MAX_VERTICES と同じ 300（design.md 3.4。T-097）。"""
        config = load_config()
        self.assertEqual(config.SIZE_PARAMS.max_vertices, 300)


if __name__ == "__main__":
    unittest.main()
