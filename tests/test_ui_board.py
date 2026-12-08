"""撮影・確認・選択の画面に出す「今の盤面」の範囲と倍率のテスト。T-109。

renderer.board_world_rect(placed_pieces) は、盤面の枠に映すワールド座標の範囲（土台と積まれたオブジェクトを
囲む範囲に余白を足したもの）を返す。
renderer.board_transform(world_rect, panel_rect) は、その範囲を枠に収める倍率と平行移動を返す。
（requirements.md・design.md には未記載。tasks.md T-109 で追加したタスク）
"""

import importlib
import unittest

import numpy as np

from src.game import config
from src.physics.world import Pose
from src.shape.piece_shape import PieceShape

BASE_X, BASE_TOP, BASE_W, BASE_H = config.PHYSICS_CONFIG.base_rect
FLOOR_Y = config.PHYSICS_CONFIG.floor_y


def load_renderer():
    """src.ui.renderer を読み込む。未実装の関数があれば各テストが個別に失敗する。"""
    return importlib.import_module("src.ui.renderer")


def make_rect_shape(w: float, h: float) -> PieceShape:
    """重心を原点とした w×h の長方形。"""
    vertices = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], dtype=np.float64)
    return PieceShape(vertices=vertices, area=w * h, length=float(np.hypot(w, h)), scale=1.0,
                      cutout=np.zeros((int(h), int(w), 4), dtype=np.uint8), centroid_in_cutout=(w / 2, h / 2))


def rect_values(rect) -> tuple[float, float, float, float]:
    return (rect.x(), rect.y(), rect.width(), rect.height())


class TestBoardWorldRect(unittest.TestCase):
    """T-109: 盤面の枠に映すワールドの範囲。"""

    def test_req_002_empty_board_shows_base_and_floor(self):
        """REQ-002（T-109）: オブジェクトがなければ、土台の左右に余白を足した幅と、土台の上面の少し上から床までを映す。"""
        renderer = load_renderer()
        x, y, w, h = rect_values(renderer.board_world_rect([]))
        side = renderer.BOARD_MARGIN_SIDE
        self.assertAlmostEqual(x, BASE_X - side)
        self.assertAlmostEqual(w, BASE_W + 2 * side)
        self.assertAlmostEqual(y, BASE_TOP - renderer.BOARD_MARGIN_TOP)
        self.assertGreaterEqual(y + h, FLOOR_Y)  # 床の上面まで入る

    def test_req_002_board_includes_highest_piece(self):
        """REQ-002（T-109）: 積まれたオブジェクトのいちばん高い点の少し上から映す。"""
        renderer = load_renderer()
        pieces = [(make_rect_shape(100, 80), Pose(640.0, BASE_TOP - 40.0, 0.0)),
                  (make_rect_shape(60, 200), Pose(600.0, BASE_TOP - 80.0 - 100.0, 0.0))]  # 上端 = BASE_TOP - 280
        x, y, w, h = rect_values(renderer.board_world_rect(pieces))
        self.assertAlmostEqual(y, BASE_TOP - 280.0 - renderer.BOARD_MARGIN_TOP)
        self.assertGreaterEqual(y + h, FLOOR_Y)
        side = renderer.BOARD_MARGIN_SIDE
        self.assertAlmostEqual(x, BASE_X - side)  # どちらも土台の上に収まっている
        self.assertAlmostEqual(w, BASE_W + 2 * side)

    def test_req_002_board_widens_for_pieces_outside_base(self):
        """REQ-002（T-109）: 土台からはみ出したオブジェクト（回転後の頂点）も左右に入れる。"""
        renderer = load_renderer()
        side = renderer.BOARD_MARGIN_SIDE
        pieces = [(make_rect_shape(100, 40), Pose(BASE_X - 30.0, BASE_TOP - 20.0, 0.0)),  # 左端 = BASE_X - 80
                  (make_rect_shape(200, 20), Pose(BASE_X + BASE_W + 40.0, 300.0, 90.0))]  # 90度で横幅 20
        x, y, w, h = rect_values(renderer.board_world_rect(pieces))
        self.assertAlmostEqual(x, BASE_X - 80.0 - side, places=6)
        self.assertAlmostEqual(x + w, max(BASE_X + BASE_W, BASE_X + BASE_W + 40.0 + 10.0) + side, places=6)

    def test_req_002_board_uses_rotated_outline(self):
        """REQ-002（T-109）: 回転したオブジェクトは、回転後の頂点で高さを決める。"""
        renderer = load_renderer()
        shape = make_rect_shape(200, 20)  # 横長。90度回すと縦に 200
        y_flat = renderer.board_world_rect([(shape, Pose(640.0, 300.0, 0.0))]).y()
        y_rotated = renderer.board_world_rect([(shape, Pose(640.0, 300.0, 90.0))]).y()
        self.assertAlmostEqual(y_flat, 300.0 - 10.0 - renderer.BOARD_MARGIN_TOP, places=6)
        self.assertAlmostEqual(y_rotated, 300.0 - 100.0 - renderer.BOARD_MARGIN_TOP, places=6)

    def test_req_002_low_pieces_do_not_cut_base(self):
        """REQ-002（T-109）: 土台より低い位置（床の上）のオブジェクトしかなくても、土台の上面は映す。"""
        renderer = load_renderer()
        pieces = [(make_rect_shape(80, 80), Pose(100.0, FLOOR_Y - 40.0, 0.0))]
        self.assertAlmostEqual(renderer.board_world_rect(pieces).y(), BASE_TOP - renderer.BOARD_MARGIN_TOP)


class TestBoardTransform(unittest.TestCase):
    """T-109: 範囲を盤面の枠に収める倍率と位置。"""

    def check_fits(self, world, panel):
        renderer = load_renderer()
        from PyQt5.QtCore import QRectF
        world_rect, panel_rect = QRectF(*world), QRectF(*panel)
        scale, (ox, oy) = renderer.board_transform(world_rect, panel_rect)
        left, top = ox + world[0] * scale, oy + world[1] * scale
        right, bottom = left + world[2] * scale, top + world[3] * scale
        eps = 1e-6
        self.assertGreaterEqual(left, panel[0] - eps)
        self.assertGreaterEqual(top, panel[1] - eps)
        self.assertLessEqual(right, panel[0] + panel[2] + eps)
        self.assertLessEqual(bottom, panel[1] + panel[3] + eps)
        # 縦か横のどちらかは枠いっぱい（最大の大きさ）
        filled_w = abs((right - left) - panel[2]) < 1e-6
        filled_h = abs((bottom - top) - panel[3]) < 1e-6
        self.assertTrue(filled_w or filled_h)
        return scale, left, top, right, bottom

    def test_req_002_wide_range_fits_width_and_sits_at_bottom(self):
        """REQ-002（T-109）: 横長の範囲は枠の幅に合わせ、床が見えるよう枠の下端にそろえる。"""
        panel = (836.0, 110.0, 420.0, 450.0)
        scale, left, top, right, bottom = self.check_fits((0.0, 400.0, 1280.0, 320.0), panel)
        self.assertAlmostEqual(scale, 420.0 / 1280.0)
        self.assertAlmostEqual(bottom, panel[1] + panel[3])

    def test_req_002_tall_range_fits_height_and_centers_horizontally(self):
        """REQ-002（T-109）: 縦に長い範囲（タワーが高い）は枠の高さに合わせ、左右の中央に置く。"""
        panel = (836.0, 110.0, 420.0, 450.0)
        scale, left, top, right, bottom = self.check_fits((0.0, -2000.0, 1280.0, 2720.0), panel)
        self.assertAlmostEqual(scale, 450.0 / 2720.0)
        self.assertAlmostEqual((left + right) / 2, panel[0] + panel[2] / 2)


class TestLayout(unittest.TestCase):
    """T-109: 盤面の枠が、ほかの部品と重ならない。"""

    def test_req_002_board_panel_does_not_overlap_image_thumbnails_or_buttons(self):
        """REQ-002, REQ-004（T-109）: 盤面の枠は、映像・撮影画像の枠、8個までのサムネイル、ボタン、ヘッダーと重ならない。"""
        renderer = load_renderer()
        panel = renderer.BOARD_PANEL_RECT
        self.assertFalse(panel.intersects(renderer.IMAGE_RECT))
        self.assertFalse(panel.intersects(renderer.HEADER_RECT))
        for cell in renderer.thumbnail_cells(8):
            self.assertFalse(panel.intersects(cell))
        for buttons in renderer._BUTTONS.values():
            for button in buttons:
                self.assertFalse(panel.intersects(button.rect), button.label)
        self.assertLessEqual(panel.right(), config.SCREEN_W - renderer.FRAME_WIDTH)


if __name__ == "__main__":
    unittest.main()
