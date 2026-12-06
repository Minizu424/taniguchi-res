"""M2 shape のテスト。T-019: データ型 SizeParams・PieceShape（design.md 3.3、DES-007）。T-021: decimate_contour（DES-005）。
T-023: polygon_area・max_length（DES-006）。
T-025: build_piece_shape の基準倍率と面積の制限（DES-007 手順1〜3）。
T-026: build_piece_shape の長さの制限・優先順位・凹形状・重心（DES-007 手順1, 4, 5）。
T-027: build_piece_shape の centroid_in_cutout（design.md 3.3、DES-007 手順5）と輪郭の点数の確認。
T-028: サムネイル make_thumbnail（DES-008）。
"""

import dataclasses
import importlib
import unittest

import numpy as np


def load_piece_shape():
    """src.shape.piece_shape を読み込む。未実装のときは各テストが個別に失敗する。"""
    return importlib.import_module("src.shape.piece_shape")


class TestSizeParams(unittest.TestCase):
    def test_req_005_size_params_is_dataclass(self):
        """REQ-005: SizeParams は dataclasses で定義されている（design.md 3.3）。"""
        module = load_piece_shape()
        self.assertTrue(dataclasses.is_dataclass(module.SizeParams))

    def test_req_005_size_params_default_max_vertices_is_300(self):
        """REQ-005 AC-005-11: SizeParams の max_vertices の既定値は 300。"""
        module = load_piece_shape()
        params = module.SizeParams(
            base_scale=0.5,
            area_min=1000.0,
            area_max=50000.0,
            length_min=40.0,
            length_max=400.0,
        )
        self.assertEqual(params.max_vertices, 300)

    def test_req_005_size_params_can_be_created_with_fields(self):
        """REQ-005: SizeParams を 3.3 のフィールドで作れる。"""
        module = load_piece_shape()
        params = module.SizeParams(
            base_scale=0.5,
            area_min=1000.0,
            area_max=50000.0,
            length_min=40.0,
            length_max=400.0,
            max_vertices=100,
        )
        self.assertEqual(params.base_scale, 0.5)
        self.assertEqual(params.area_min, 1000.0)
        self.assertEqual(params.area_max, 50000.0)
        self.assertEqual(params.length_min, 40.0)
        self.assertEqual(params.length_max, 400.0)
        self.assertEqual(params.max_vertices, 100)

    def test_req_005_size_params_field_order(self):
        """REQ-005: SizeParams のフィールドは 3.3 の順に並ぶ。"""
        module = load_piece_shape()
        names = [f.name for f in dataclasses.fields(module.SizeParams)]
        self.assertEqual(
            names,
            ["base_scale", "area_min", "area_max", "length_min", "length_max", "max_vertices"],
        )


class TestPieceShape(unittest.TestCase):
    def setUp(self):
        self.vertices = np.array(
            [[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]], dtype=np.float64
        )
        self.cutout = np.zeros((10, 10, 4), dtype=np.uint8)

    def test_req_005_piece_shape_is_dataclass(self):
        """REQ-005: PieceShape は dataclasses で定義されている（design.md 3.3）。"""
        module = load_piece_shape()
        self.assertTrue(dataclasses.is_dataclass(module.PieceShape))

    def test_req_005_piece_shape_can_be_created_with_fields(self):
        """REQ-005: PieceShape を 3.3 のフィールドで作れる。"""
        module = load_piece_shape()
        shape = module.PieceShape(
            vertices=self.vertices,
            area=100.0,
            length=10.0 * np.sqrt(2.0),
            scale=0.5,
            cutout=self.cutout,
            centroid_in_cutout=(5.0, 5.0),
        )
        np.testing.assert_array_equal(shape.vertices, self.vertices)
        self.assertEqual(shape.vertices.dtype, np.float64)
        self.assertEqual(shape.area, 100.0)
        self.assertAlmostEqual(shape.length, 10.0 * np.sqrt(2.0))
        self.assertEqual(shape.scale, 0.5)
        self.assertIs(shape.cutout, self.cutout)
        self.assertEqual(shape.centroid_in_cutout, (5.0, 5.0))

    def test_req_005_piece_shape_field_order(self):
        """REQ-005: PieceShape のフィールドは 3.3 の順に並ぶ。"""
        module = load_piece_shape()
        names = [f.name for f in dataclasses.fields(module.PieceShape)]
        self.assertEqual(
            names,
            ["vertices", "area", "length", "scale", "cutout", "centroid_in_cutout"],
        )



def make_points(n):
    """互いに異なる n 個の点 (n, 2) float64。円周上に順に並べる（順序を確かめやすいよう、x に通し番号を足す）。"""
    t = np.arange(n, dtype=np.float64)
    angle = 2 * np.pi * t / n
    return np.stack([100 * np.cos(angle) + t * 1e-3, 100 * np.sin(angle)], axis=1)


# L字形の角（反時計回り）。(100, 100) が凹みの頂点
L_CORNERS = [(0, 0), (200, 0), (200, 100), (100, 100), (100, 200), (0, 200)]
L_CONCAVE = (100.0, 100.0)


def make_dense_l_shape():
    """L字形の辺の上に1px ごとに点を置いた点列 (800, 2)。角はインデックス 0, 200, 300, 400, 500, 600。

    凹みの頂点 (100, 100) はインデックス 400 にあり、300 点に間引くと k = 150（⌊150×800/300⌋ = 400）で選ばれる。
    """
    points = []
    for (x0, y0), (x1, y1) in zip(L_CORNERS, L_CORNERS[1:] + L_CORNERS[:1]):
        steps = int(max(abs(x1 - x0), abs(y1 - y0)))
        for i in range(steps):
            points.append((x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps))
    return np.array(points, dtype=np.float64)


class TestDecimateContour(unittest.TestCase):
    """T-021: 頂点の間引き decimate_contour（REQ-005 AC-005-2, AC-005-11 / DES-005）。"""

    def decimate(self, points, *args, **kwargs):
        return load_piece_shape().decimate_contour(points, *args, **kwargs)

    def test_req_005_ac_005_2_3_and_300_points_are_returned_in_order(self):
        """REQ-005 (AC-005-2): 点数 3・300 の点列は、すべての点が順序どおりに返る。"""
        for n in (3, 300):
            with self.subTest(n=n):
                points = make_points(n)
                result = self.decimate(points)
                self.assertEqual(result.shape, (n, 2))
                np.testing.assert_array_equal(result, points)

    def test_req_005_ac_005_2_result_is_a_copy_when_not_decimated(self):
        """REQ-005 (AC-005-2) / DES-005: 点数が上限以下のときはコピーを返す（戻り値を変えても入力は変わらない）。"""
        points = make_points(10)
        original = points.copy()
        result = self.decimate(points)
        self.assertIsNot(result, points)
        result[0] = (9999.0, 9999.0)
        np.testing.assert_array_equal(points, original)

    def test_req_005_ac_005_11_301_and_1000_points_become_300_by_index_formula(self):
        """REQ-005 (AC-005-11): 点数 301・1000 の点列は 300 点になり、k 番目が ⌊k×N/300⌋ 番目の点と一致する。"""
        for n in (301, 1000):
            with self.subTest(n=n):
                points = make_points(n)
                result = self.decimate(points)
                self.assertEqual(result.shape, (300, 2))
                for k in range(300):
                    np.testing.assert_array_equal(result[k], points[(k * n) // 300])

    def test_req_005_ac_005_11_order_is_kept(self):
        """REQ-005 (AC-005-11): 間引いた点は、元の点列の順序を保つ（元のインデックスが単調に増える）。"""
        for n in (301, 1000):
            with self.subTest(n=n):
                points = make_points(n)
                result = self.decimate(points)
                index_of = {tuple(p): i for i, p in enumerate(points.tolist())}
                indices = [index_of[tuple(p)] for p in result.tolist()]
                self.assertEqual(indices, sorted(indices))
                self.assertEqual(len(set(indices)), 300)

    def test_req_005_ac_005_11_max_points_argument_is_used(self):
        """REQ-005 (AC-005-11) / DES-005: max_points を渡すと、その点数に間引く（k 番目は ⌊k×N/max_points⌋ 番目）。"""
        points = make_points(100)
        result = self.decimate(points, max_points=30)
        self.assertEqual(result.shape, (30, 2))
        for k in range(30):
            np.testing.assert_array_equal(result[k], points[(k * 100) // 30])

    def test_req_005_ac_005_2_concave_vertex_of_l_shape_is_kept(self):
        """REQ-005 (AC-005-2): 凹んだ点列（L字形の角6点）で、凹みの頂点が残る（凸包化しない）。"""
        points = np.array(L_CORNERS, dtype=np.float64)
        result = self.decimate(points)
        np.testing.assert_array_equal(result, points)
        self.assertIn(L_CONCAVE, [tuple(p) for p in result.tolist()])

    def test_req_005_ac_005_11_concave_vertex_of_dense_l_shape_is_kept(self):
        """REQ-005 (AC-005-2, AC-005-11): 間引きが起きる L字形（800点）でも、凹みの頂点が残る（凸包化しない）。"""
        points = make_dense_l_shape()
        self.assertEqual(len(points), 800)
        result = self.decimate(points)
        self.assertEqual(result.shape, (300, 2))
        self.assertIn(L_CONCAVE, [tuple(p) for p in result.tolist()])

    def test_req_005_fewer_than_3_points_raise_value_error(self):
        """REQ-005 / DES-005: 点数 2（と 0・1）で ValueError。"""
        for n in (2, 1, 0):
            with self.subTest(n=n):
                with self.assertRaises(ValueError):
                    self.decimate(make_points(n))



# 手計算できる図形: (名前, 頂点列（反時計回り、y 上向きとして）, 面積, 長さ)
SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]  # 一辺10: 面積 100、長さ 10√2（対角線）
RECTANGLE = [(0, 0), (30, 0), (30, 40), (0, 40)]  # 30×40: 面積 1200、長さ 50（対角線）
# L字形（凹形状）: 20×10 + 10×20 = 400。長さは (20, 0)〜(0, 30) の √(20² + 30²) = √1300
L_SHAPE = [(0, 0), (20, 0), (20, 10), (10, 10), (10, 30), (0, 30)]
AREA_LENGTH_CASES = [
    ("square", SQUARE, 100.0, 10.0 * np.sqrt(2.0)),
    ("rectangle", RECTANGLE, 1200.0, 50.0),
    ("l_shape", L_SHAPE, 400.0, np.sqrt(1300.0)),
]


def rotate(points, degrees, center=(0.0, 0.0)):
    """点列を center のまわりに degrees 度回転する。"""
    theta = np.deg2rad(degrees)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    c = np.asarray(center, dtype=np.float64)
    return (np.asarray(points, dtype=np.float64) - c) @ rot.T + c


class TestPolygonArea(unittest.TestCase):
    """T-023: 面積 polygon_area（REQ-005 AC-005-6, AC-005-10 / DES-006）。"""

    def area(self, points):
        return load_piece_shape().polygon_area(np.asarray(points, dtype=np.float64))

    def test_req_005_ac_005_6_area_of_hand_computable_shapes(self):
        """REQ-005 (AC-005-6, AC-005-10): 正方形・長方形・L字形（凹形状）の面積（px²）が手計算と一致する（誤差1e-6）。"""
        for name, points, area, _ in AREA_LENGTH_CASES:
            with self.subTest(shape=name):
                self.assertAlmostEqual(self.area(points), area, delta=1e-6)

    def test_req_005_ac_005_6_area_does_not_depend_on_orientation(self):
        """REQ-005 (AC-005-6): 頂点の向き（時計回り・反時計回り）で面積が変わらず、正の値になる。"""
        for name, points, area, _ in AREA_LENGTH_CASES:
            with self.subTest(shape=name):
                ccw = self.area(points)
                cw = self.area(points[::-1])
                self.assertGreater(cw, 0)
                self.assertAlmostEqual(cw, ccw, delta=1e-6)
                self.assertAlmostEqual(cw, area, delta=1e-6)

    def test_req_005_ac_005_6_area_returns_float(self):
        """REQ-005 / DES-006: polygon_area は float を返す。"""
        self.assertIsInstance(self.area(SQUARE), float)

    def test_req_005_area_fewer_than_3_points_raise_value_error(self):
        """REQ-005 / DES-006: 点数 2 で ValueError。"""
        with self.assertRaises(ValueError):
            self.area([(0, 0), (10, 0)])


class TestMaxLength(unittest.TestCase):
    """T-023: 長さ max_length（REQ-005 AC-005-7, AC-005-10 / DES-006）。"""

    def length(self, points):
        return load_piece_shape().max_length(np.asarray(points, dtype=np.float64))

    def test_req_005_ac_005_7_length_of_hand_computable_shapes(self):
        """REQ-005 (AC-005-7, AC-005-10): 正方形（10√2）・長方形・L字形（凹形状）の長さ（px）が手計算と一致する（誤差1e-6）。"""
        for name, points, _, length in AREA_LENGTH_CASES:
            with self.subTest(shape=name):
                self.assertAlmostEqual(self.length(points), length, delta=1e-6)

    def test_req_005_ac_005_7_length_does_not_change_with_rotation(self):
        """REQ-005 (AC-005-7): 長さが回転（30度）で変わらない（誤差1e-6）。"""
        for name, points, _, length in AREA_LENGTH_CASES:
            with self.subTest(shape=name):
                rotated = rotate(points, 30.0, center=(5.0, 7.0))
                self.assertAlmostEqual(self.length(rotated), length, delta=1e-6)

    def test_req_005_ac_005_7_length_does_not_depend_on_orientation(self):
        """REQ-005 (AC-005-7): 頂点の向き（時計回り・反時計回り）で長さが変わらない。"""
        for name, points, _, length in AREA_LENGTH_CASES:
            with self.subTest(shape=name):
                self.assertAlmostEqual(self.length(points[::-1]), length, delta=1e-6)

    def test_req_005_ac_005_7_length_returns_float(self):
        """REQ-005 / DES-006: max_length は float を返す。"""
        self.assertIsInstance(self.length(SQUARE), float)

    def test_req_005_length_fewer_than_3_points_raise_value_error(self):
        """REQ-005 / DES-006: 点数 2 で ValueError（2点間の距離は求まるが、多角形ではないため）。"""
        with self.assertRaises(ValueError):
            self.length([(0, 0), (10, 0)])



def shoelace_area(points):
    """テスト用: 多角形の面積の絶対値（座標から面積を求める公式）。"""
    p = np.asarray(points, dtype=np.float64)
    x, y = p[:, 0], p[:, 1]
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0


def pairwise_max_length(points):
    """テスト用: 任意の2頂点間の距離の最大値。"""
    p = np.asarray(points, dtype=np.float64)
    diff = p[:, None, :] - p[None, :, :]
    return float(np.sqrt((diff ** 2).sum(axis=2)).max())


def rect_contour(x, y, w, h):
    """撮影画像の座標で、(x, y) を左上とする w×h の長方形の角4点（面積 w×h）。"""
    return np.array([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], dtype=np.float64)


def dense_rect_contour(x, y, w, h, n):
    """長方形の辺の上に n 点を順に並べた輪郭（角を含む。n は 4 の倍数、w = h のとき辺ごとに n/4 点）。"""
    per_side = n // 4
    t = np.arange(per_side, dtype=np.float64) / per_side
    sides = [
        np.stack([x + w * t, np.full(per_side, y)], axis=1),
        np.stack([np.full(per_side, x + w), y + h * t], axis=1),
        np.stack([x + w - w * t, np.full(per_side, y + h)], axis=1),
        np.stack([np.full(per_side, x), y + h - h * t], axis=1),
    ]
    return np.concatenate(sides)


def make_candidate(contour, image_size=(720, 1280)):
    """輪郭から Candidate を作る（マスク・切り抜き画像は輪郭の外接長方形に合わせた単純なもの）。"""
    extraction = importlib.import_module("src.vision.extraction")
    contour = np.asarray(contour, dtype=np.float64)
    x0, y0 = np.floor(contour.min(axis=0)).astype(int)
    x1, y1 = np.ceil(contour.max(axis=0)).astype(int)
    mask = np.zeros(image_size, dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    cutout = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
    cutout[:, :, :3] = (40, 120, 200)
    cutout[:, :, 3] = 255
    return extraction.Candidate(
        mask=mask, contour=contour, cutout=cutout, bbox=(int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
        source="classic", score=1.0,
    )


# 長さの制限がかからない広い範囲（T-025 は面積の制限だけを確かめるため）
WIDE_LENGTH = {"length_min": 1.0, "length_max": 1.0e6}


class TestBuildPieceShapeScaleAndArea(unittest.TestCase):
    """T-025: ゲーム内形状の生成 1: 基準倍率と面積の制限（REQ-005 AC-005-4, 005-5, 005-6, 005-10, 005-2 / DES-007 手順1〜3）。"""

    def build(self, contour, **params):
        module = load_piece_shape()
        return module.build_piece_shape(make_candidate(contour), module.SizeParams(**params))

    def assert_scaled_translation_of(self, vertices, contour, scale):
        """vertices が contour × scale を平行移動しただけのもの（順序・頂点数も同じ）であることを確かめる。"""
        expected = np.asarray(contour, dtype=np.float64) * scale
        self.assertEqual(vertices.shape, expected.shape)
        offset = vertices - expected
        np.testing.assert_allclose(offset, np.broadcast_to(offset[0], offset.shape), atol=1e-6)

    def test_req_005_ac_005_4_in_range_vertices_are_contour_times_base_scale(self):
        """REQ-005 (AC-005-4): 面積・長さが範囲内なら、頂点が輪郭×base_scale（平行移動のみの差）で、scale == base_scale。"""
        cases = [
            ("square", rect_contour(100, 80, 40, 40)),  # ×2 で 80×80（面積 6400）
            ("rectangle", rect_contour(300, 200, 60, 30)),  # ×2 で 120×60（面積 7200）
        ]
        for name, contour in cases:
            with self.subTest(shape=name):
                piece = self.build(contour, base_scale=2.0, area_min=100.0, area_max=1.0e6, **WIDE_LENGTH)
                self.assertEqual(piece.scale, 2.0)
                self.assert_scaled_translation_of(piece.vertices, contour, 2.0)
                self.assertAlmostEqual(piece.area, shoelace_area(contour) * 4.0, delta=1e-6)

    def test_req_005_ac_005_6_area_below_min_is_enlarged_to_min(self):
        """REQ-005 (AC-005-6): 面積が下限未満なら、面積が下限に等しくなる（誤差1e-6）。"""
        cases = [
            ("square", rect_contour(100, 100, 10, 10), 2500.0),  # 面積 100 → 2500
            ("rectangle", rect_contour(100, 100, 20, 5), 3600.0),  # 面積 100 → 3600
        ]
        for name, contour, area_min in cases:
            with self.subTest(shape=name):
                piece = self.build(contour, base_scale=1.0, area_min=area_min, area_max=1.0e6, **WIDE_LENGTH)
                self.assertAlmostEqual(piece.area, area_min, delta=1e-6)
                self.assertAlmostEqual(shoelace_area(piece.vertices), area_min, delta=1e-6)

    def test_req_005_ac_005_6_area_above_max_is_shrunk_to_max(self):
        """REQ-005 (AC-005-6): 面積が上限超なら、面積が上限に等しくなる（誤差1e-6）。"""
        cases = [
            ("square", rect_contour(100, 100, 100, 100), 4000.0),  # 面積 10000 → 4000
            ("rectangle", rect_contour(100, 100, 200, 50), 2500.0),  # 面積 10000 → 2500
        ]
        for name, contour, area_max in cases:
            with self.subTest(shape=name):
                piece = self.build(contour, base_scale=1.0, area_min=1.0, area_max=area_max, **WIDE_LENGTH)
                self.assertAlmostEqual(piece.area, area_max, delta=1e-6)
                self.assertAlmostEqual(shoelace_area(piece.vertices), area_max, delta=1e-6)

    def test_req_005_ac_005_6_area_limit_uses_one_scale_for_all_vertices(self):
        """REQ-005 (AC-005-5, AC-005-6): 面積の制限をかけても、頂点は輪郭×scale の平行移動で、scale² × 元の面積 = 面積。"""
        contour = rect_contour(100, 100, 20, 5)
        piece = self.build(contour, base_scale=1.5, area_min=3600.0, area_max=1.0e6, **WIDE_LENGTH)
        self.assert_scaled_translation_of(piece.vertices, contour, piece.scale)
        self.assertAlmostEqual(piece.scale ** 2 * shoelace_area(contour), 3600.0, delta=1e-6)

    def test_req_005_ac_005_5_aspect_ratio_is_kept(self):
        """REQ-005 (AC-005-5): 拡大・縮小（基準倍率・面積の下限・上限）の前後で縦横比が変わらない。"""
        contour = rect_contour(100, 100, 80, 20)  # 縦横比 4:1、面積 1600
        for area_min, area_max in [(100.0, 1.0e6), (6400.0, 1.0e6), (1.0, 400.0)]:
            with self.subTest(area_min=area_min, area_max=area_max):
                piece = self.build(contour, base_scale=1.5, area_min=area_min, area_max=area_max, **WIDE_LENGTH)
                w, h = piece.vertices.max(axis=0) - piece.vertices.min(axis=0)
                self.assertAlmostEqual(w / h, 4.0, delta=1e-9)

    def test_req_005_ac_005_10_area_and_length_are_px_values_of_vertices(self):
        """REQ-005 (AC-005-10): area・length は、頂点（px）から計算した面積・長さと一致する（誤差1e-6）。"""
        cases = [
            ("in_range", rect_contour(100, 80, 40, 40), dict(area_min=100.0, area_max=1.0e6)),
            ("below_min", rect_contour(100, 100, 20, 5), dict(area_min=3600.0, area_max=1.0e6)),
            ("above_max", rect_contour(100, 100, 200, 50), dict(area_min=1.0, area_max=2500.0)),
        ]
        for name, contour, area_params in cases:
            with self.subTest(case=name):
                piece = self.build(contour, base_scale=2.0, **area_params, **WIDE_LENGTH)
                self.assertAlmostEqual(piece.area, shoelace_area(piece.vertices), delta=1e-6)
                self.assertAlmostEqual(piece.length, pairwise_max_length(piece.vertices), delta=1e-6)

    def test_req_005_ac_005_2_up_to_300_points_keep_vertex_count(self):
        """REQ-005 (AC-005-2): 点数300以下の輪郭は、頂点数が変わらない（すべての点を順序どおりに使う）。"""
        for n in (4, 100, 300):
            with self.subTest(n=n):
                contour = dense_rect_contour(200, 150, 60, 60, n)
                piece = self.build(contour, base_scale=1.0, area_min=1.0, area_max=1.0e6, **WIDE_LENGTH)
                self.assertEqual(len(piece.vertices), n)
                self.assert_scaled_translation_of(piece.vertices, contour, piece.scale)



def polygon_centroid(points):
    """テスト用: 多角形の面としての重心（design.md D-12）。頂点の座標の平均ではない。"""
    p = np.asarray(points, dtype=np.float64)
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    signed_area = cross.sum() / 2.0
    cx = ((x + x1) * cross).sum() / (6.0 * signed_area)
    cy = ((y + y1) * cross).sum() / (6.0 * signed_area)
    return np.array([cx, cy])


def uneven_rect_contour(x, y, w, h, extra):
    """長方形の下辺にだけ extra 個の点を足した輪郭。頂点の座標の平均が、面としての重心から下にずれる。"""
    bottom = [(x + w * (i + 1) / (extra + 1), y) for i in range(extra)]
    return np.array([(x, y), *bottom, (x + w, y), (x + w, y + h), (x, y + h)], dtype=np.float64)


# L字形の輪郭（撮影画像の座標）。インデックス 3 の (150, 150) が凹みの頂点
L_CONTOUR = np.array([(100, 100), (200, 100), (200, 150), (150, 150), (150, 250), (100, 250)], dtype=np.float64)

# 面積の制限がかからない広い範囲（長さの制限だけを確かめるとき）
WIDE_AREA = {"area_min": 1.0, "area_max": 1.0e9}


class TestBuildPieceShapeLengthAndShape(unittest.TestCase):
    """T-026: ゲーム内形状の生成 2: 長さの制限・優先順位・凹形状・重心（REQ-005 AC-005-7, 005-8, 005-9, 005-3, 005-11 / DES-007 手順1, 4, 5）。"""

    def build(self, contour, **params):
        module = load_piece_shape()
        return module.build_piece_shape(make_candidate(contour), module.SizeParams(**params))

    def assert_scaled_translation_of(self, vertices, contour, scale):
        """vertices が contour × scale を平行移動しただけのもの（順序・頂点数も同じ）であることを確かめる。"""
        expected = np.asarray(contour, dtype=np.float64) * scale
        self.assertEqual(vertices.shape, expected.shape)
        offset = vertices - expected
        np.testing.assert_allclose(offset, np.broadcast_to(offset[0], offset.shape), atol=1e-6)

    def test_req_005_ac_005_7_length_below_min_is_enlarged_to_min(self):
        """REQ-005 (AC-005-7): 長さが下限未満なら、長さが下限に等しくなる（誤差1e-6）。"""
        contour = rect_contour(100, 100, 10, 10)  # 長さ 10√2 ≈ 14.1
        piece = self.build(contour, base_scale=1.0, **WIDE_AREA, length_min=50.0, length_max=1000.0)
        self.assertAlmostEqual(piece.length, 50.0, delta=1e-6)
        self.assertAlmostEqual(pairwise_max_length(piece.vertices), 50.0, delta=1e-6)

    def test_req_005_ac_005_7_length_above_max_is_shrunk_to_max(self):
        """REQ-005 (AC-005-7): 長さが上限超なら、長さが上限に等しくなる（誤差1e-6）。"""
        contour = rect_contour(100, 100, 100, 100)  # 長さ 100√2 ≈ 141.4
        piece = self.build(contour, base_scale=1.0, **WIDE_AREA, length_min=1.0, length_max=100.0)
        self.assertAlmostEqual(piece.length, 100.0, delta=1e-6)
        self.assertAlmostEqual(pairwise_max_length(piece.vertices), 100.0, delta=1e-6)

    def test_req_005_ac_005_8_length_limit_wins_over_area_limit(self):
        """REQ-005 (AC-005-8): 10×200 の長方形で面積を下限まで拡大すると長さが上限を超える場合、長さは上限に等しく、面積は下限未満。"""
        contour = rect_contour(100, 100, 10, 200)  # 面積 2000、長さ ≈ 200.25
        # 面積を 8000 にするには 2 倍（長さ ≈ 400.5）が必要だが、長さの上限は 300
        piece = self.build(contour, base_scale=1.0, area_min=8000.0, area_max=1.0e6, length_min=1.0, length_max=300.0)
        self.assertAlmostEqual(piece.length, 300.0, delta=1e-6)
        self.assertLess(piece.area, 8000.0)
        expected_area = 2000.0 * (300.0 / pairwise_max_length(contour)) ** 2
        self.assertAlmostEqual(piece.area, expected_area, delta=1e-6)

    def test_req_005_ac_005_8_length_is_always_within_limits(self):
        """REQ-005 (AC-005-8): どの入力でも length_min ≤ length ≤ length_max。"""
        rng = np.random.default_rng(0)
        contours = [
            rect_contour(100, 100, 10, 200),
            rect_contour(100, 100, 300, 5),
            rect_contour(100, 100, 3, 3),
            L_CONTOUR,
            uneven_rect_contour(100, 100, 100, 50, 40),
        ]
        for _ in range(5):  # 星形のでこぼこした輪郭（乱数は固定）
            angles = np.sort(rng.uniform(0, 2 * np.pi, 40))
            radii = rng.uniform(20, 150, 40)
            contours.append(np.stack([400 + radii * np.cos(angles), 300 + radii * np.sin(angles)], axis=1))
        param_sets = [
            dict(base_scale=1.0, area_min=1000.0, area_max=20000.0, length_min=40.0, length_max=200.0),
            dict(base_scale=0.3, area_min=5000.0, area_max=8000.0, length_min=80.0, length_max=120.0),
            dict(base_scale=3.0, area_min=100.0, area_max=500.0, length_min=60.0, length_max=90.0),
            dict(base_scale=1.0, area_min=50000.0, area_max=90000.0, length_min=10.0, length_max=50.0),
        ]
        for i, contour in enumerate(contours):
            for j, params in enumerate(param_sets):
                with self.subTest(contour=i, params=j):
                    piece = self.build(contour, **params)
                    self.assertGreaterEqual(piece.length, params["length_min"] - 1e-6)
                    self.assertLessEqual(piece.length, params["length_max"] + 1e-6)

    def test_req_005_ac_005_9_concave_vertex_of_l_shape_is_kept(self):
        """REQ-005 (AC-005-9): L字形の凹みの頂点が残り、凹形状のまま（面積が凸包の面積より小さい）。"""
        piece = self.build(L_CONTOUR, base_scale=1.0, **WIDE_AREA, length_min=1.0, length_max=1000.0)
        self.assert_scaled_translation_of(piece.vertices, L_CONTOUR, piece.scale)
        # 凹みの頂点（インデックス 3）は、隣の2頂点 (200, 150)・(150, 250) を結ぶ線より内側にある
        offset = piece.vertices[0] - L_CONTOUR[0] * piece.scale
        np.testing.assert_allclose(piece.vertices[3], L_CONTOUR[3] * piece.scale + offset, atol=1e-6)
        hull_area = 100 * 150 - 0.5 * 50 * 100  # L字形の凸包（右上の角を斜めに結んだ五角形）
        self.assertAlmostEqual(piece.area, 100 * 50 + 50 * 100, delta=1e-6)
        self.assertLess(piece.area, hull_area)

    def test_req_005_dsg_007_area_centroid_is_at_origin(self):
        """REQ-005 / DES-007 手順5・D-12: 頂点列の面としての重心が原点（誤差1e-6）。点が偏って並ぶ輪郭・L字形でも成り立つ。"""
        cases = [
            ("rectangle", rect_contour(100, 100, 100, 50)),
            ("uneven_rectangle", uneven_rect_contour(100, 100, 100, 50, 40)),
            ("l_shape", L_CONTOUR),
        ]
        for name, contour in cases:
            with self.subTest(shape=name):
                piece = self.build(contour, base_scale=1.5, **WIDE_AREA, length_min=1.0, length_max=1000.0)
                np.testing.assert_allclose(polygon_centroid(piece.vertices), (0.0, 0.0), atol=1e-6)

    def test_req_005_dsg_007_centroid_is_not_the_vertex_mean(self):
        """REQ-005 / D-12: 点が偏って並ぶ輪郭では、頂点の座標の平均は原点にならない（面としての重心を使っている）。"""
        contour = uneven_rect_contour(100, 100, 100, 50, 40)
        piece = self.build(contour, base_scale=1.0, **WIDE_AREA, length_min=1.0, length_max=1000.0)
        mean = piece.vertices.mean(axis=0)
        self.assertGreater(np.linalg.norm(mean), 1.0)

    def test_req_005_ac_005_3_different_contours_give_different_vertices(self):
        """REQ-005 (AC-005-3): 同じ物体を想定した縦横の異なる2つの輪郭から、異なる頂点列ができる。"""
        params = dict(base_scale=1.0, **WIDE_AREA, length_min=1.0, length_max=1000.0)
        pairs = [
            ("100x50_vs_50x100", rect_contour(100, 100, 100, 50), rect_contour(100, 100, 50, 100)),
            ("square_vs_rectangle", rect_contour(100, 100, 70, 70), rect_contour(100, 100, 100, 50)),
        ]
        for name, a, b in pairs:
            with self.subTest(pair=name):
                va = self.build(a, **params).vertices
                vb = self.build(b, **params).vertices
                self.assertFalse(va.shape == vb.shape and np.allclose(va, vb, atol=1e-6))

    def test_req_005_ac_005_11_1000_points_become_300_vertices(self):
        """REQ-005 (AC-005-11): 点数1000の輪郭で頂点数が300（⌊k×1000/300⌋ 番目の点 × 倍率の平行移動）。"""
        contour = dense_rect_contour(200, 150, 100, 100, 1000)
        params = dict(base_scale=1.0, **WIDE_AREA, length_min=1.0, length_max=1000.0, max_vertices=300)
        piece = self.build(contour, **params)
        self.assertEqual(len(piece.vertices), 300)
        selected = contour[(np.arange(300) * 1000) // 300]
        self.assert_scaled_translation_of(piece.vertices, selected, piece.scale)

    def test_req_005_dsg_007_cutout_is_scaled_by_final_scale(self):
        """REQ-005 / DES-007 手順5: cutout の大きさが、元の切り抜き画像 × 最終倍率（誤差1px）で、BGRA。"""
        contour = rect_contour(100, 100, 80, 40)  # 元の切り抜き画像は 80×40
        cases = [
            ("base_scale", dict(base_scale=1.5, **WIDE_AREA, length_min=1.0, length_max=1000.0)),
            ("area_min", dict(base_scale=1.0, area_min=12800.0, area_max=1.0e6, length_min=1.0, length_max=1000.0)),
            ("length_max", dict(base_scale=1.0, **WIDE_AREA, length_min=1.0, length_max=30.0)),
        ]
        for name, params in cases:
            with self.subTest(case=name):
                piece = self.build(contour, **params)
                h, w = piece.cutout.shape[:2]
                self.assertLessEqual(abs(w - 80 * piece.scale), 1.0)
                self.assertLessEqual(abs(h - 40 * piece.scale), 1.0)
                self.assertEqual(piece.cutout.shape[2], 4)
                self.assertEqual(piece.cutout.dtype, np.uint8)



def make_candidate_from_mask(mask):
    """実際の抽出と同じ手順（外側の輪郭・make_cutout）で、マスクから Candidate を作る。"""
    import cv2

    extraction = importlib.import_module("src.vision.extraction")
    image = np.zeros((*mask.shape, 3), dtype=np.uint8)
    image[:, :] = (30, 160, 90)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    cutout, bbox = extraction.make_cutout(image, mask)
    return extraction.Candidate(mask=mask, contour=contour, cutout=cutout, bbox=bbox, source="classic", score=1.0)


def alpha_centroid(cutout):
    """切り抜き画像の不透明な画素（アルファ > 127）の重心。左上の角を原点とし、画素 i の中心は i + 0.5。"""
    ys, xs = np.nonzero(cutout[:, :, 3] > 127)
    return np.array([xs.mean() + 0.5, ys.mean() + 0.5])


class TestBuildPieceShapeCentroidInCutout(unittest.TestCase):
    """T-027: centroid_in_cutout（design.md 3.3、DES-007 手順5）と輪郭の点数の確認（DES-007 例外）。"""

    def masks(self):
        """長方形・L字形（凹形状）のマスク（撮影画像と同じ大きさ）。"""
        rect = np.zeros((480, 640), dtype=np.uint8)
        rect[100:180, 200:360] = 255  # 160×80
        l_shape = np.zeros((480, 640), dtype=np.uint8)
        l_shape[100:150, 100:250] = 255
        l_shape[150:300, 100:160] = 255
        return [("rectangle", rect), ("l_shape", l_shape)]

    def build(self, candidate, base_scale):
        module = load_piece_shape()
        params = module.SizeParams(base_scale=base_scale, area_min=1.0, area_max=1.0e9, length_min=1.0, length_max=1.0e6)
        return module.build_piece_shape(candidate, params)

    def test_req_005_dsg_007_centroid_in_cutout_matches_object_in_cutout(self):
        """REQ-005 / DES-007 手順5・3.3: centroid_in_cutout が、切り抜き画像の中の物体の重心と一致する（誤差1px）。"""
        for name, mask in self.masks():
            for base_scale in (0.5, 1.0, 2.5):
                with self.subTest(shape=name, base_scale=base_scale):
                    piece = self.build(make_candidate_from_mask(mask), base_scale)
                    self.assertEqual(len(piece.centroid_in_cutout), 2)
                    np.testing.assert_allclose(piece.centroid_in_cutout, alpha_centroid(piece.cutout), atol=1.0)

    def test_req_005_dsg_007_vertices_moved_by_centroid_in_cutout_lie_on_cutout(self):
        """REQ-005 / 3.3: vertices を centroid_in_cutout だけ平行移動すると、切り抜き画像の範囲に収まり、物体の輪郭に重なる。

        輪郭（cv2.findContours）の点は画素の中心を通るため、物体の端から半画素×倍率だけ内側にある。
        そのため誤差は 1px + 0.5×倍率 とする。
        """
        for name, mask in self.masks():
            for base_scale in (0.5, 1.0, 2.5):
                with self.subTest(shape=name, base_scale=base_scale):
                    piece = self.build(make_candidate_from_mask(mask), base_scale)
                    moved = piece.vertices + np.asarray(piece.centroid_in_cutout)
                    h, w = piece.cutout.shape[:2]
                    self.assertGreaterEqual(moved[:, 0].min(), -1.0)
                    self.assertGreaterEqual(moved[:, 1].min(), -1.0)
                    self.assertLessEqual(moved[:, 0].max(), w + 1.0)
                    self.assertLessEqual(moved[:, 1].max(), h + 1.0)
                    # 各頂点の近く（1px + 0.5×倍率 以内）に、不透明な画素と透明な画素（または画像の外）の両方がある（＝輪郭の上）
                    r = 1 + int(np.ceil(0.5 * piece.scale))
                    alpha = np.pad(piece.cutout[:, :, 3] > 127, r + 1, constant_values=False)
                    for x, y in moved:
                        ix, iy = int(np.floor(x)) + r + 1, int(np.floor(y)) + r + 1
                        window = alpha[iy - r:iy + r + 1, ix - r:ix + r + 1]
                        self.assertTrue(window.any() and not window.all(), (x, y))

    def test_req_005_dsg_007_fewer_than_3_contour_points_raise_value_error(self):
        """REQ-005 / DES-007 例外: 輪郭の点数が3未満なら ValueError。"""
        candidate = make_candidate(rect_contour(100, 100, 10, 10))
        candidate.contour = candidate.contour[:2]
        module = load_piece_shape()
        params = module.SizeParams(base_scale=1.0, area_min=1.0, area_max=1.0e6, length_min=1.0, length_max=1.0e6)
        with self.assertRaises(ValueError):
            module.build_piece_shape(candidate, params)



def make_square_piece(side):
    """一辺 side px の正方形の PieceShape を直接作る（頂点は重心を原点、切り抜き画像は side×side の BGRA）。"""
    module = load_piece_shape()
    half = side / 2.0
    vertices = np.array([(-half, -half), (half, -half), (half, half), (-half, half)], dtype=np.float64)
    cutout = np.zeros((side, side, 4), dtype=np.uint8)
    cutout[:, :, :3] = (200, 100, 50)
    cutout[:, :, 3] = 255
    return module.PieceShape(
        vertices=vertices, area=float(side * side), length=float(side * np.sqrt(2.0)), scale=1.0,
        cutout=cutout, centroid_in_cutout=(half, half),
    )


def make_built_piece(width, height, base_scale):
    """width×height の長方形のマスクから、実際の抽出と同じ手順で作った PieceShape（build_piece_shape）。"""
    module = load_piece_shape()
    mask = np.zeros((600, 800), dtype=np.uint8)
    mask[50:50 + height, 60:60 + width] = 255
    params = module.SizeParams(base_scale=base_scale, area_min=1.0, area_max=1.0e9, length_min=1.0, length_max=1.0e6)
    return module.build_piece_shape(make_candidate_from_mask(mask), params)


def vertex_bbox_size(piece):
    """形状の外接長方形の幅・高さ（px）。"""
    w, h = piece.vertices.max(axis=0) - piece.vertices.min(axis=0)
    return float(w), float(h)


class TestMakeThumbnail(unittest.TestCase):
    """T-028: サムネイル make_thumbnail（REQ-004 AC-004-1, AC-004-5 / DES-008）。"""

    def thumbnail(self, piece):
        return load_piece_shape().make_thumbnail(piece)

    def test_req_004_ac_004_1_thumbnail_is_bgra(self):
        """REQ-004 (AC-004-1): サムネイルは BGRA（(h, w, 4) の uint8）。"""
        for side in (100, 200):
            with self.subTest(side=side):
                thumb = self.thumbnail(make_square_piece(side))
                self.assertEqual(thumb.ndim, 3)
                self.assertEqual(thumb.shape[2], 4)
                self.assertEqual(thumb.dtype, np.uint8)

    def test_req_004_ac_004_5_thumbnail_size_equals_shape_bbox(self):
        """REQ-004 (AC-004-5) / DES-008: 一辺100px・200px の正方形のサムネイルの大きさが、形状の外接長方形の px と一致する（誤差1px）。"""
        for side in (100, 200):
            with self.subTest(side=side):
                piece = make_square_piece(side)
                h, w = self.thumbnail(piece).shape[:2]
                bw, bh = vertex_bbox_size(piece)
                self.assertLessEqual(abs(w - bw), 1.0)
                self.assertLessEqual(abs(h - bh), 1.0)

    def test_req_004_ac_004_5_thumbnail_size_ratio_equals_shape_size_ratio(self):
        """REQ-004 (AC-004-5): 2つのサムネイルの幅・高さの比が、ゲーム内形状の大きさの比と一致する（誤差1px）。"""
        small, large = make_square_piece(100), make_square_piece(200)
        sh, sw = self.thumbnail(small).shape[:2]
        lh, lw = self.thumbnail(large).shape[:2]
        (sbw, sbh), (lbw, lbh) = vertex_bbox_size(small), vertex_bbox_size(large)
        self.assertLessEqual(abs(lw - sw * lbw / sbw), 1.0)
        self.assertLessEqual(abs(lh - sh * lbh / sbh), 1.0)

    def test_req_004_ac_004_5_built_shapes_keep_game_scale(self):
        """REQ-004 (AC-004-5): build_piece_shape で作った大きさの異なる形状でも、サムネイルはゲーム内と同じ縮尺。

        輪郭の点は画素の中心を通るため、外接長方形は切り抜き画像より scale だけ小さい（design.md 3.3）。
        そのため外接長方形との誤差は 1px + scale とする。大きさの比は誤差1px。
        """
        # (名前, 形状 a, 形状 b, ゲーム内での大きさの比 b / a)
        cases = [
            ("square_100_vs_200", make_built_piece(100, 100, 1.0), make_built_piece(200, 200, 1.0), 2.0),
            ("rect_scale_0.5_vs_1.5", make_built_piece(160, 80, 0.5), make_built_piece(160, 80, 1.5), 3.0),
        ]
        for name, a, b, ratio in cases:
            with self.subTest(case=name):
                thumbs = [self.thumbnail(a), self.thumbnail(b)]
                for piece, thumb in zip((a, b), thumbs):
                    h, w = thumb.shape[:2]
                    bw, bh = vertex_bbox_size(piece)
                    self.assertEqual(thumb.shape[2], 4)
                    self.assertLessEqual(abs(w - bw), 1.0 + piece.scale)
                    self.assertLessEqual(abs(h - bh), 1.0 + piece.scale)
                (ah, aw), (bh_, bw_) = thumbs[0].shape[:2], thumbs[1].shape[:2]
                self.assertLessEqual(abs(bw_ - aw * ratio), 1.0)
                self.assertLessEqual(abs(bh_ - ah * ratio), 1.0)


if __name__ == "__main__":
    unittest.main()
