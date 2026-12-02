"""M5 ui の座標の換算 LetterboxTransform（DES-015）のテスト。T-075。"""

import importlib
import unittest

GAME_W = 1280
GAME_H = 720


def load_transform():
    """src.ui.coords.LetterboxTransform を読み込む。未実装のときは各テストが個別に失敗する。"""
    return importlib.import_module("src.ui.coords").LetterboxTransform


class PairAssertMixin:
    def assertPairAlmostEqual(self, actual, expected, delta=1e-6):
        self.assertEqual(len(actual), 2)
        self.assertAlmostEqual(actual[0], expected[0], delta=delta)
        self.assertAlmostEqual(actual[1], expected[1], delta=delta)


class TestScaleAndOffset(PairAssertMixin, unittest.TestCase):
    def test_nfr_004_same_size_window_has_scale_1_and_no_offset(self):
        """NFR-004-1: ウィンドウ 1280×720 で scale == 1、offset == (0, 0)。"""
        LetterboxTransform = load_transform()
        transform = LetterboxTransform(1280, 720)
        self.assertAlmostEqual(transform.scale, 1.0)
        self.assertPairAlmostEqual(transform.offset, (0.0, 0.0))

    def test_nfr_004_double_size_window_has_scale_2_and_halves_drag(self):
        """NFR-004-3: 2560×1440 で scale == 2、to_game で 100 ピクセルの移動が 50 になる。"""
        LetterboxTransform = load_transform()
        transform = LetterboxTransform(2560, 1440)
        self.assertAlmostEqual(transform.scale, 2.0)
        self.assertPairAlmostEqual(transform.offset, (0.0, 0.0))

        start = transform.to_game(400.0, 300.0)
        moved_x = transform.to_game(500.0, 300.0)
        moved_y = transform.to_game(400.0, 400.0)
        self.assertAlmostEqual(moved_x[0] - start[0], 50.0, delta=1e-6)
        self.assertAlmostEqual(moved_x[1] - start[1], 0.0, delta=1e-6)
        self.assertAlmostEqual(moved_y[0] - start[0], 0.0, delta=1e-6)
        self.assertAlmostEqual(moved_y[1] - start[1], 50.0, delta=1e-6)

    def test_nfr_004_wide_window_has_side_bars(self):
        """NFR-004-2: 1920×720 で scale == 1、左右の黒い帯 offset == (320, 0)。"""
        LetterboxTransform = load_transform()
        transform = LetterboxTransform(1920, 720)
        self.assertAlmostEqual(transform.scale, 1.0)
        self.assertPairAlmostEqual(transform.offset, (320.0, 0.0))

    def test_nfr_004_tall_window_has_top_and_bottom_bars(self):
        """NFR-004-2: 1280×1000 で scale == 1、上下の黒い帯 offset == (0, 140)。"""
        LetterboxTransform = load_transform()
        transform = LetterboxTransform(1280, 1000)
        self.assertAlmostEqual(transform.scale, 1.0)
        self.assertPairAlmostEqual(transform.offset, (0.0, 140.0))


class TestRoundTrip(PairAssertMixin, unittest.TestCase):
    def test_nfr_004_to_game_inverts_to_window(self):
        """NFR-004, REQ-006 AC-006-1: 任意の点で to_game(to_window(p)) == p（誤差 1e-6）。"""
        LetterboxTransform = load_transform()
        windows = [(1280, 720), (2560, 1440), (1920, 720), (1280, 1000),
                   (800, 600), (1366.5, 768.25), (333, 999)]
        points = [(0.0, 0.0), (1280.0, 720.0), (640.0, 360.0),
                  (12.345, 678.9), (-50.0, -20.0), (1500.0, 900.0)]
        for window_w, window_h in windows:
            transform = LetterboxTransform(window_w, window_h)
            for gx, gy in points:
                with self.subTest(window=(window_w, window_h), point=(gx, gy)):
                    wx, wy = transform.to_window(gx, gy)
                    self.assertPairAlmostEqual(transform.to_game(wx, wy), (gx, gy))


class TestInvalidWindow(unittest.TestCase):
    def test_nfr_004_non_positive_window_raises_value_error(self):
        """NFR-004: ウィンドウの幅または高さが0以下なら ValueError。"""
        LetterboxTransform = load_transform()
        for window_w, window_h in [(0, 720), (1280, 0), (-1, 720), (1280, -1), (0, 0)]:
            with self.subTest(window=(window_w, window_h)):
                with self.assertRaises(ValueError):
                    LetterboxTransform(window_w, window_h)


class TestGameSizeIsFixed(PairAssertMixin, unittest.TestCase):
    def test_nfr_004_game_screen_is_always_1280x720(self):
        """NFR-004-1: どのウィンドウの大きさでも、ゲーム画面の大きさは 1280×720。

        ウィンドウ上でゲーム画面が表示される範囲（左上 offset、大きさ 1280×720 × scale）の
        四隅を to_game で換算すると、ゲーム画面の四隅 (0, 0)〜(1280, 720) になることで確認する。
        また、その範囲がウィンドウに収まり、縦横のどちらかはウィンドウいっぱいになる（収まる最大の scale）。
        """
        LetterboxTransform = load_transform()
        windows = [(1280, 720), (2560, 1440), (1920, 720), (1280, 1000),
                   (800, 600), (640, 1080), (3840, 1600), (1366.5, 768.25)]
        for window_w, window_h in windows:
            with self.subTest(window=(window_w, window_h)):
                transform = LetterboxTransform(window_w, window_h)
                scale = transform.scale
                ox, oy = transform.offset
                self.assertGreater(scale, 0)

                left, top = ox, oy
                right, bottom = ox + GAME_W * scale, oy + GAME_H * scale
                self.assertPairAlmostEqual(transform.to_game(left, top), (0.0, 0.0))
                self.assertPairAlmostEqual(transform.to_game(right, bottom), (float(GAME_W), float(GAME_H)))
                self.assertPairAlmostEqual(transform.to_window(0.0, 0.0), (left, top))
                self.assertPairAlmostEqual(transform.to_window(GAME_W, GAME_H), (right, bottom))

                # ゲーム画面がウィンドウに収まり、黒い帯は左右（または上下）で同じ幅
                self.assertGreaterEqual(ox, -1e-6)
                self.assertGreaterEqual(oy, -1e-6)
                self.assertAlmostEqual(right + ox, window_w, delta=1e-6)
                self.assertAlmostEqual(bottom + oy, window_h, delta=1e-6)
                # 収まる最大の倍率なので、帯はどちらか一方の向きにしかない
                self.assertTrue(abs(ox) < 1e-6 or abs(oy) < 1e-6)


if __name__ == "__main__":
    unittest.main()
