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


if __name__ == "__main__":
    unittest.main()
