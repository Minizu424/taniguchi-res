"""M1 vision のテスト。"""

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


if __name__ == "__main__":
    unittest.main()
