"""M4 game の表示範囲のスクロール ViewScroller（DES-013）のテスト。T-059。

余白の定義（AC-006-9）: タワーの最上部と、落下開始の高さにあるオブジェクトの下端との画面上の距離。
ワールド座標・画面座標とも y は下向きで、screen_y = world_y - view_top_y（design.md 3.2）。
ここでは piece_bottom_offset を「オブジェクトの重心から下端までの距離（下向きが正）」と解釈し、
    余白 = (tower_top_y - view_top_y) - (drop_screen_y + piece_bottom_offset)
とする。
"""

import importlib
import unittest

MIN_GAP = 150
SECONDS = 0.5
DROP_SCREEN_Y = 80.0


def load_view_scroller():
    """src.game.scroll.ViewScroller を読み込む。未実装のときは各テストが個別に失敗する。"""
    return importlib.import_module("src.game.scroll").ViewScroller


def gap(view_top_y, tower_top_y, piece_bottom_offset, drop_screen_y=DROP_SCREEN_Y):
    """画面上の余白（タワーの最上部 − 落下開始の高さにあるオブジェクトの下端）。"""
    return (tower_top_y - view_top_y) - (drop_screen_y + piece_bottom_offset)


class TestPlan(unittest.TestCase):
    def test_req_006_plan_keeps_view_when_gap_is_enough(self):
        """REQ-006 AC-006-9: 余白が150px 以上なら plan は現在の view_top_y を返す。"""
        ViewScroller = load_view_scroller()
        scroller = ViewScroller()
        cases = [
            # (view_top_y, tower_top_y, piece_bottom_offset)
            (0.0, 550.0, 50.0),     # 土台だけ（余白 420）
            (0.0, 300.0, 50.0),     # 余白 170
            (0.0, 280.0, 50.0),     # 余白ちょうど 150（境界）
            (-200.0, 100.0, 30.0),  # スクロール済みの状態で余白 190
        ]
        for view_top_y, tower_top_y, offset in cases:
            with self.subTest(view_top_y=view_top_y, tower_top_y=tower_top_y, offset=offset):
                self.assertGreaterEqual(gap(view_top_y, tower_top_y, offset), MIN_GAP)
                result = scroller.plan(view_top_y, tower_top_y, offset, DROP_SCREEN_Y)
                self.assertEqual(result, view_top_y)

    def test_req_006_plan_scrolls_up_until_gap_is_150(self):
        """REQ-006 AC-006-9: 余白が150px 未満なら、余白がちょうど150px 以上になる view_top_y を返し、現在値より小さい。"""
        ViewScroller = load_view_scroller()
        scroller = ViewScroller()
        cases = [
            # (view_top_y, tower_top_y, piece_bottom_offset)
            (0.0, 279.0, 50.0),     # 余白 149（境界のすぐ下）
            (0.0, 200.0, 50.0),     # 余白 70
            (-80.0, 0.0, 50.0),     # スクロール済みの状態で余白 -50（重なっている）
            (-300.0, -250.0, 120.0),
        ]
        for view_top_y, tower_top_y, offset in cases:
            with self.subTest(view_top_y=view_top_y, tower_top_y=tower_top_y, offset=offset):
                self.assertLess(gap(view_top_y, tower_top_y, offset), MIN_GAP)
                result = scroller.plan(view_top_y, tower_top_y, offset, DROP_SCREEN_Y)
                self.assertLess(result, view_top_y)
                new_gap = gap(result, tower_top_y, offset)
                self.assertGreaterEqual(new_gap, MIN_GAP - 1e-6)
                self.assertLess(new_gap, MIN_GAP + 1.0)


class TestScrollMotion(unittest.TestCase):
    def test_req_006_update_reaches_midpoint_and_end(self):
        """REQ-006 AC-006-24: update(0.25) で開始と終了の中間、合計0.5秒で終了位置に一致する。"""
        ViewScroller = load_view_scroller()
        scroller = ViewScroller()
        from_y, to_y = 0.0, -80.0
        scroller.start(from_y, to_y)
        self.assertAlmostEqual(scroller.update(0.25), (from_y + to_y) / 2, places=6)
        self.assertAlmostEqual(scroller.update(0.25), to_y, places=6)

    def test_req_006_update_reaches_end_with_small_steps(self):
        """REQ-006 AC-006-24: 細かい dt に分けても、合計0.5秒で終了位置に一致する。"""
        ViewScroller = load_view_scroller()
        scroller = ViewScroller()
        from_y, to_y = -120.0, -330.0
        scroller.start(from_y, to_y)
        value = None
        for _ in range(5):
            value = scroller.update(0.1)
        self.assertAlmostEqual(value, to_y, places=6)

    def test_req_006_update_moves_monotonically(self):
        """REQ-006 AC-006-24: 途中の値は開始位置から終了位置まで一方向に単調に変わる。"""
        ViewScroller = load_view_scroller()
        scroller = ViewScroller()
        from_y, to_y = 0.0, -200.0
        scroller.start(from_y, to_y)
        previous = from_y
        for _ in range(10):
            value = scroller.update(0.05)
            self.assertLessEqual(value, previous)
            self.assertGreaterEqual(value, to_y - 1e-6)
            self.assertLessEqual(value, from_y)
            previous = value
        self.assertAlmostEqual(previous, to_y, places=6)
        # 0.5秒を過ぎても終了位置から動かない
        self.assertAlmostEqual(scroller.update(0.1), to_y, places=6)

    def test_req_006_is_scrolling_false_after_seconds(self):
        """REQ-006 AC-006-24: start の後はスクロール中で、0.5秒経過後に is_scrolling() が False。"""
        ViewScroller = load_view_scroller()
        scroller = ViewScroller()
        scroller.start(0.0, -80.0)
        self.assertTrue(scroller.is_scrolling())
        scroller.update(0.25)
        self.assertTrue(scroller.is_scrolling())
        scroller.update(0.25)
        self.assertFalse(scroller.is_scrolling())


if __name__ == "__main__":
    unittest.main()
