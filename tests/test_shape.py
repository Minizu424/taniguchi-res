"""M2 shape のテスト。T-019: データ型 SizeParams・PieceShape（design.md 3.3、DES-007）。T-021: decimate_contour（DES-005）。"""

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


if __name__ == "__main__":
    unittest.main()
