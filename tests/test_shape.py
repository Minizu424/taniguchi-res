"""M2 shape のデータ型 SizeParams・PieceShape（design.md 3.3、DES-007）のテスト。T-019。"""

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


if __name__ == "__main__":
    unittest.main()
