"""M1 vision のテスト。"""

import dataclasses
import importlib
import os
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(REPO_ROOT, "models", "yolov8n-seg.onnx")


class TestYoloModelFile(unittest.TestCase):
    """T-002: YOLOv8n-seg の ONNX ファイルの配置（REQ-003 備考, AC-003-5 / DES-003）。"""

    def test_req_003_model_file_exists(self):
        """REQ-003: models/yolov8n-seg.onnx がリポジトリにある。"""
        self.assertTrue(os.path.isfile(MODEL_PATH), f"モデルファイルがない: {MODEL_PATH}")

    def test_req_003_model_loads_with_cv2_dnn(self):
        """REQ-003 (AC-003-5): cv2.dnn.readNetFromONNX で読み込める。"""
        import cv2

        net = cv2.dnn.readNetFromONNX(MODEL_PATH)
        self.assertFalse(net.empty())


EXTRACTION_DIR = os.path.join(REPO_ROOT, "data", "test_images", "extraction")
IN_NAMES = [f"in_{i:02d}.jpg" for i in range(1, 11)]
OUT_NAMES = [f"out_{i:02d}.jpg" for i in range(1, 11)]


class TestExtractionImages(unittest.TestCase):
    """T-003: 物体抽出のテスト画像20枚（REQ-003 AC-003-2, AC-003-7 / DES-003 7章）。

    クラス内外の中身と背景色（2色以上）は自動では確かめられないため、
    レビュー者が手動で確認する（T-003 の確認方法）。
    """

    def test_req_003_ac_003_7_exactly_20_images(self):
        """REQ-003 (AC-003-2, AC-003-7): 画像はちょうど20枚。"""
        names = [n for n in os.listdir(EXTRACTION_DIR) if not n.startswith(".")]
        self.assertEqual(len(names), 20, sorted(names))

    def test_req_003_ac_003_7_names_show_in_and_out_of_class(self):
        """REQ-003 (AC-003-7): クラス内10枚が in_01〜in_10、クラス外10枚が out_01〜out_10。"""
        names = {n for n in os.listdir(EXTRACTION_DIR) if not n.startswith(".")}
        self.assertEqual(names, set(IN_NAMES + OUT_NAMES))

    def test_req_003_ac_003_7_images_are_readable(self):
        """REQ-003 (AC-003-2): 20枚すべてを cv2.imread で読み込める。"""
        import cv2

        for name in IN_NAMES + OUT_NAMES:
            with self.subTest(name=name):
                image = cv2.imread(os.path.join(EXTRACTION_DIR, name))
                self.assertIsNotNone(image, f"読み込めない: {name}")


def load_extraction():
    """src.vision.extraction を読み込む。未実装のときは各テストが個別に失敗する。"""
    return importlib.import_module("src.vision.extraction")


def make_candidate_fields(source="yolo", score=0.87):
    """3.3 の Candidate のフィールドに合う値を作る（10×8 画像の中の 4×3 の物体）。"""
    import numpy as np

    mask = np.zeros((8, 10), dtype=np.uint8)
    mask[2:5, 3:7] = 255
    contour = np.array([[3.0, 2.0], [6.0, 2.0], [6.0, 4.0], [3.0, 4.0]], dtype=np.float64)
    cutout = np.zeros((3, 4, 4), dtype=np.uint8)
    cutout[:, :, 3] = 255
    return {
        "mask": mask,
        "contour": contour,
        "cutout": cutout,
        "bbox": (3, 2, 4, 3),
        "source": source,
        "score": score,
    }


class TestCandidate(unittest.TestCase):
    """T-004: Candidate のデータ型（REQ-003 / DES-003、design.md 3.3）。"""

    def test_req_003_candidate_can_be_created_with_keywords(self):
        """REQ-003: Candidate を mask, contour, cutout, bbox, source, score のキーワード引数で作れる。"""
        import numpy as np

        extraction = load_extraction()
        fields = make_candidate_fields()
        candidate = extraction.Candidate(**fields)
        np.testing.assert_array_equal(candidate.mask, fields["mask"])
        np.testing.assert_array_equal(candidate.contour, fields["contour"])
        np.testing.assert_array_equal(candidate.cutout, fields["cutout"])
        self.assertEqual(candidate.bbox, (3, 2, 4, 3))
        self.assertEqual(candidate.source, "yolo")
        self.assertEqual(candidate.score, 0.87)

    def test_req_003_candidate_can_be_created_in_field_order(self):
        """REQ-003: Candidate を 3.3 のフィールドの順（mask, contour, cutout, bbox, source, score）で作れる。"""
        extraction = load_extraction()
        f = make_candidate_fields(source="classic", score=1.0)
        candidate = extraction.Candidate(
            f["mask"], f["contour"], f["cutout"], f["bbox"], f["source"], f["score"]
        )
        self.assertIs(candidate.mask, f["mask"])
        self.assertIs(candidate.contour, f["contour"])
        self.assertIs(candidate.cutout, f["cutout"])
        self.assertEqual(candidate.bbox, (3, 2, 4, 3))
        self.assertEqual(candidate.source, "classic")
        self.assertEqual(candidate.score, 1.0)

    def test_req_003_candidate_is_a_dataclass_with_3_3_fields(self):
        """REQ-003: Candidate は dataclass で、フィールドは 3.3 のとおり。"""
        extraction = load_extraction()
        self.assertTrue(dataclasses.is_dataclass(extraction.Candidate))
        names = [f.name for f in dataclasses.fields(extraction.Candidate)]
        self.assertEqual(names, ["mask", "contour", "cutout", "bbox", "source", "score"])


class TestExtractionResult(unittest.TestCase):
    """T-004: ExtractionResult のデータ型（REQ-003 / DES-003、design.md 3.3）。"""

    def test_req_003_extraction_result_can_be_created_with_candidates_and_method(self):
        """REQ-003: ExtractionResult を candidates, method で作れる。"""
        extraction = load_extraction()
        candidate = extraction.Candidate(**make_candidate_fields())
        result = extraction.ExtractionResult(candidates=[candidate], method="yolo")
        self.assertEqual(len(result.candidates), 1)
        self.assertIs(result.candidates[0], candidate)
        self.assertEqual(result.method, "yolo")

    def test_req_003_extraction_result_can_be_created_in_field_order(self):
        """REQ-003: ExtractionResult を (candidates, method) の順で作れる。"""
        extraction = load_extraction()
        candidate = extraction.Candidate(**make_candidate_fields(source="classic", score=1.0))
        result = extraction.ExtractionResult([candidate], "classic")
        self.assertIs(result.candidates[0], candidate)
        self.assertEqual(result.method, "classic")

    def test_req_003_extraction_result_can_have_no_candidates(self):
        """REQ-003 (AC-003-3): 候補0個・method="none" の ExtractionResult を作れる。"""
        extraction = load_extraction()
        result = extraction.ExtractionResult(candidates=[], method="none")
        self.assertEqual(result.candidates, [])
        self.assertEqual(result.method, "none")

    def test_req_003_extraction_result_is_a_dataclass_with_3_3_fields(self):
        """REQ-003: ExtractionResult は dataclass で、フィールドは 3.3 のとおり。"""
        extraction = load_extraction()
        self.assertTrue(dataclasses.is_dataclass(extraction.ExtractionResult))
        names = [f.name for f in dataclasses.fields(extraction.ExtractionResult)]
        self.assertEqual(names, ["candidates", "method"])


def make_bgr_image(width, height):
    """幅 width・高さ height の BGR uint8 画像（中身はグラデーション）を作る。"""
    import numpy as np

    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = (np.arange(width) % 256).astype(np.uint8)[np.newaxis, :]
    image[:, :, 1] = (np.arange(height) % 256).astype(np.uint8)[:, np.newaxis]
    image[:, :, 2] = 128
    return image


class TestNormalizeCapture(unittest.TestCase):
    """T-006: 撮影画像の正規化 normalize_capture（REQ-003, REQ-005 / DES-002、9章 D-05）。"""

    # (幅, 高さ): 横長・縦長・正方形
    SIZES = [(640, 480), (480, 640), (2000, 2000)]

    def test_req_005_long_side_becomes_1280(self):
        """REQ-005 (AC-005-4 の前提): 横長・縦長・正方形の画像で、出力の長辺が 1280。"""
        extraction = load_extraction()
        for width, height in self.SIZES:
            with self.subTest(size=(width, height)):
                out = extraction.normalize_capture(make_bgr_image(width, height))
                self.assertEqual(max(out.shape[0], out.shape[1]), 1280)

    def test_req_005_aspect_ratio_is_kept_within_1px(self):
        """REQ-005: 縦横比が保たれる（短辺が期待値から1px以内）。長辺の向きも変わらない。"""
        extraction = load_extraction()
        for width, height in self.SIZES:
            with self.subTest(size=(width, height)):
                out = extraction.normalize_capture(make_bgr_image(width, height))
                out_h, out_w = out.shape[:2]
                scale = 1280 / max(width, height)
                self.assertLessEqual(abs(out_w - width * scale), 1.0)
                self.assertLessEqual(abs(out_h - height * scale), 1.0)

    def test_req_003_output_is_bgr_uint8_hw3(self):
        """REQ-003: 出力は BGR の uint8 (H, W, 3)。"""
        import numpy as np

        extraction = load_extraction()
        for width, height in self.SIZES:
            with self.subTest(size=(width, height)):
                out = extraction.normalize_capture(make_bgr_image(width, height))
                self.assertIsInstance(out, np.ndarray)
                self.assertEqual(out.dtype, np.uint8)
                self.assertEqual(out.ndim, 3)
                self.assertEqual(out.shape[2], 3)

    def test_req_003_channel_order_is_kept(self):
        """REQ-003: チャンネルの並び（BGR）を入れ替えない。単色画像は同じ色のまま。"""
        import numpy as np

        extraction = load_extraction()
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        image[:, :] = (200, 100, 30)  # B, G, R
        out = extraction.normalize_capture(image)
        np.testing.assert_array_equal(out[out.shape[0] // 2, out.shape[1] // 2], [200, 100, 30])

    def test_req_003_long_side_argument_is_used(self):
        """REQ-003 (DES-002): long_side を指定すると、その長さが長辺になる。"""
        extraction = load_extraction()
        out = extraction.normalize_capture(make_bgr_image(640, 480), long_side=320)
        self.assertEqual(out.shape[:2], (240, 320))

    def test_req_003_2d_image_raises_value_error(self):
        """REQ-003 (DES-002): 2次元（グレースケール）の入力は ValueError。"""
        import numpy as np

        extraction = load_extraction()
        with self.assertRaises(ValueError):
            extraction.normalize_capture(np.zeros((480, 640), dtype=np.uint8))

    def test_req_003_float_image_raises_value_error(self):
        """REQ-003 (DES-002): float の入力は ValueError。"""
        import numpy as np

        extraction = load_extraction()
        with self.assertRaises(ValueError):
            extraction.normalize_capture(np.zeros((480, 640, 3), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
